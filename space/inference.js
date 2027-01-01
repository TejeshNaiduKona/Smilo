// A dedicated worker per session. Only static assets are fetched.
importScripts("./opencv.js", "./ort.wasm.min.js");
let detector, model, meta, previous=[], nextId=1;
async function load(){
  self.cv=await self.cv;
  const cascade=await fetch("./faces.xml");
  cv.FS_createDataFile("/", "faces.xml", new Uint8Array(await cascade.arrayBuffer()), true, false, false);
  detector=new cv.CascadeClassifier();
  if(!detector.load("faces.xml")) throw Error("Missing cascade");
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths=new URL("./",self.location.href).href;
  meta=await (await fetch("./model.json")).json();
  model=await ort.InferenceSession.create("./model.onnx",{executionProviders:["wasm"]});
}
const ready=load();

function detect(image){
  const src=cv.matFromImageData(image), gray=new cv.Mat(), boxes=new cv.RectVector();
  try{
    cv.cvtColor(src,gray,cv.COLOR_RGBA2GRAY);
    detector.detectMultiScale(gray,boxes,1.1,5,0,new cv.Size(30,30),new cv.Size());
    return Array.from({length:boxes.size()},(_,i)=>{
      const r=boxes.get(i);
      return [r.x,r.y,r.width,r.height];
    }).sort((a,b)=>a[0]-b[0]);
  }finally{src.delete();gray.delete();boxes.delete()}
}

function overlap([x,y,w,h],[u,v,s,t]){
  const area=Math.max(0,Math.min(x+w,u+s)-Math.max(x,u))*Math.max(0,Math.min(y+h,v+t)-Math.max(y,v));
  return area/(w*h+s*t-area);
}

async function classify(image){
  await ready;
  const boxes=detect(image);
  const size=meta.size, area=size*size;
  const frame=new OffscreenCanvas(image.width,image.height);
  frame.getContext("2d").putImageData(image,0,0);
  const ctx=new OffscreenCanvas(size,size).getContext("2d",{willReadFrequently:true});
  const matches=new Map(), used=new Set();
  const pairs=boxes.flatMap((box,i)=>previous.map(old=>({i,old,iou:overlap(box,old.box)})));
  for(const {i,old,iou} of pairs.sort((a,b)=>b.iou-a.iou)){
    if(iou>=0.3 && !matches.has(i) && !used.has(old.id)){
      matches.set(i,old);
      used.add(old.id);
    }
  }
  const faces=[];
  for(const [index,box] of boxes.entries()){
    ctx.drawImage(frame,...box,0,0,size,size);
    const pixels=ctx.getImageData(0,0,size,size).data;
    const inputs=new Float32Array(3*area);
    for(let c=0;c<3;c++) for(let i=0;i<area;i++){
      inputs[c*area+i]=(pixels[4*i+c]/255-meta.mean[c])/meta.std[c];
    }
    const {logits}=await model.run({images:new ort.Tensor("float32",inputs,[1,3,size,size])});
    const raw=Array.from(logits.data);
    logits.dispose();
    const max=Math.max(...raw), exp=raw.map(n=>Math.exp(n-max));
    const sum=exp.reduce((a,b)=>a+b,0);
    const old=matches.get(index), scores={};
    for(const [i,name] of meta.classes.entries()){
      const value=exp[i]/sum;
      scores[name]=old ? 0.65*old.scores[name]+0.35*value : value;
    }
    const best=meta.classes.reduce((a,b)=>scores[a]>=scores[b]?a:b);
    const confidence=scores[best];
    faces.push({id:old?.id ?? nextId++,box,scores,confidence,label:confidence>=0.55?best:"uncertain"});
  }
  previous=faces;
  return faces;
}
self.onmessage=async event=>{
  try{postMessage(await classify(event.data))}
  catch(error){console.error(String(error));setTimeout(()=>{throw error},0)}
};

