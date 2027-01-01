"use strict";
const $ = id => document.getElementById(id);
const video = document.querySelector("video");
const buffer = document.createElement("canvas");
const shown = document.createElement("canvas");
const view = $("view");
const ctx = view.getContext("2d");
const names = ["happy","neutral","surprise","sad","angry","fear","disgust"];
const colors = ["#ffc45b","#b5b1fc","#66d4bd","#7bbcf8","#ff877c","#d3a4fd","#b3d879"];
const mouths = ["M7 14Q12 21 17 14","M8 16h8","M10 16a2 3 0 1 0 4 0a2 3 0 1 0-4 0",
  "M7 18Q12 12 17 18","M8 17Q12 14 16 17M6 7l4 2m4 0 4-2","M9 18q3-9 6 0ZM6 7l3-2m6 0 3 2","M7 16q2-4 5 0t5-1"];
const title = s => s[0].toUpperCase()+s.slice(1);
const percent = n => Math.round(n*100)+"%";
names.forEach((name,i)=>{
  const row=document.createElement("div");
  row.className="row";
  row.innerHTML=`<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="11" fill="${colors[i]}"/>
    <path d="M8 10v1m8-1v1${mouths[i]}" stroke="#30263c" stroke-width="1.6" fill="none" stroke-linecap="round"/></svg>
    <span>${title(name)}</span><div class="track"><div id="${name}" style="width:0;background:${colors[i]}"></div></div><span id="${name}Value">—</span>`;
  $("bars").append(row);
});
let session=0, stream, socket, timer, faces=[], counts={};
function stats(){
  $("totals").textContent=Object.entries(counts).map(([k,n])=>title(k)+" "+n).join("  ·  ") || "No live predictions counted yet.";
}
$("count").onchange=()=>{
  $("stats").hidden=!$("count").checked;
  counts={};
  stats();
};
$("reset").onclick=()=>{counts={};stats()};
function render(){
  const selected=faces.find(f=>f.id===Number($("face").value)) || faces[0];
  $("label").textContent=selected ? title(selected.label) : view.hidden ? "Waiting for a face" : "No face detected";
  $("score").textContent=selected ? percent(selected.confidence) : "—";
  for(const name of names){
    $(name).style.width=selected ? percent(selected.scores[name]) : "0%";
    $(name+"Value").textContent=selected ? percent(selected.scores[name]) : "—";
  }
  if(view.hidden) return;
  ctx.drawImage(shown,0,0,view.width,view.height);
  const scale=view.width/shown.width;
  const size=Math.max(12,Math.round(view.width/38));
  ctx.font="bold "+size+"px Segoe UI";
  faces.forEach(f=>{
    const [x,y,w,h]=f.box.map(v=>v*scale);
    const color=f===selected ? "#b4ffdf" : "#e6daff";
    ctx.lineWidth=Math.max(2,size/7);
    ctx.strokeStyle=ctx.fillStyle=color;
    ctx.strokeRect(x,y,w,h);
    const text="#"+f.id+" "+title(f.label)+" "+percent(f.confidence);
    const width=ctx.measureText(text).width+12;
    const left=Math.max(0,Math.min(x,view.width-width)), top=Math.max(y-size-10,0);
    ctx.fillRect(left,top,width,size+10);
    ctx.fillStyle="#222139";
    ctx.fillText(text,left+6,top+size+1);
  });
}
$("face").onchange=render;
function controls(live){
  $("stop").hidden=!live;
  $("start").hidden=live;
  $("snapshot").hidden=!live || view.hidden;
  $("clear").hidden=live || view.hidden;
  $("upload").hidden=live;
  $("empty").hidden=!view.hidden;
  $("badge").hidden=view.hidden;
}
function stop(keep=false){
  session++;
  clearTimeout(timer);
  stream?.getTracks().forEach(track=>track.stop());
  stream=null;
  video.srcObject=null;
  socket?.close();
  socket=null;
  if(!keep){
    faces=[];
    $("face").hidden=view.hidden=true;
    $("face").replaceChildren();
    view.width=shown.width=buffer.width=1;
    render();
  }else $("badge").textContent="Snapshot";
  $("error").textContent="";
  $("empty").querySelector("h2").textContent="Camera is off";
  controls(false);
}
function fail(id,message){
  if(id!==session) return;
  stop();
  $("error").textContent=message;
}
function analyze(source,id,live){
  const localWorker=document.body.dataset.engine==="browser";
  const ws=localWorker ? new Worker("./inference.js") : new WebSocket("ws://"+location.host+"/frames");
  socket=localWorker ? {close:()=>ws.terminate()} : ws;
  const send=()=>{
    if(session!==id) return;
    const w=live ? video.videoWidth : source.width, h=live ? video.videoHeight : source.height;
    if(!w || !h) return fail(id,"No camera frame available. Try again.");
    const scale=Math.min(1,(live?800:1440)/Math.max(w,h));
    buffer.width=Math.max(1,Math.round(w*scale));
    buffer.height=Math.max(1,Math.round(h*scale));
    buffer.getContext("2d").drawImage(source,0,0,buffer.width,buffer.height);
    if(!live) source.close();
    if(localWorker){
      const pixels=buffer.getContext("2d").getImageData(0,0,buffer.width,buffer.height);
      ws.postMessage(pixels,[pixels.data.buffer]);
      return;
    }
    buffer.toBlob(blob=>{
      if(id!==session) return;
      if(!blob || ws.readyState!==1) return fail(id,"Could not send frame. Try again.");
      ws.send(blob);
    },"image/jpeg",0.92);
  };
  if(localWorker){
    ws.onerror=()=>fail(id,"Browser inference failed. Reload and try again.");
    send();
  }else ws.onopen=send;
  ws.onclose=()=>fail(id,"Connection closed. Check the local server and try again.");
  ws.onmessage=event=>{
    if(id!==session) return;
    faces=localWorker ? event.data : JSON.parse(event.data);
    const last=$("face").value;
    if([...$("face").options].map(o=>o.value).join()!==faces.map(f=>f.id).join()){
      $("face").replaceChildren(...faces.map(f=>new Option("Face "+f.id,f.id)));
      if(faces.some(f=>String(f.id)===last)) $("face").value=last;
    }
    $("face").hidden=faces.length<2;
    if(live && $("count").checked){
      faces.forEach(f=>counts[f.label]=(counts[f.label]||0)+1);
      stats();
    }
    shown.width=buffer.width;
    shown.height=buffer.height;
    const zoom=Math.max(1,480/Math.max(shown.width,shown.height));
    view.width=Math.round(shown.width*zoom);
    view.height=Math.round(shown.height*zoom);
    shown.getContext("2d").drawImage(buffer,0,0);
    view.hidden=false;
    $("badge").textContent=(live?"Live":"Photo")+" · "+faces.length+" face"+(faces.length===1?"":"s");
    controls(live);
    render();
    if(live) timer=setTimeout(send,65);
    else {ws.onclose=null;socket.close();socket=null}
  };
}
$("start").onclick=async()=>{
  stop();
  const id=session;
  controls(true);
  $("empty").querySelector("h2").textContent="Starting camera…";
  try{
    const media=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
    if(session!==id) return media.getTracks().forEach(t=>t.stop());
    stream=media;
    media.getVideoTracks()[0].onended=()=>fail(id,"Camera disconnected.");
    video.srcObject=media;
    await video.play();
    if(id===session) analyze(video,id,true);
  }catch(e){console.warn(e);fail(id,"Camera unavailable. Check permissions or upload a photo.")}
};
$("stop").onclick=$("clear").onclick=()=>stop();
$("snapshot").onclick=()=>stop(true);
$("upload").onclick=()=>$("file").click();
$("file").onchange=async()=>{
  const file=$("file").files[0];
  if(!file) return;
  $("file").value="";
  stop();
  const id=session;
  $("empty").querySelector("h2").textContent="Analyzing photo…";
  try{
    const img=await createImageBitmap(file);
    if(id===session) analyze(img,id,false);
    else img.close();
  }catch{fail(id,"Unable to open that image. Try a JPEG or PNG.")}
};
window.addEventListener("pagehide",()=>stop());
