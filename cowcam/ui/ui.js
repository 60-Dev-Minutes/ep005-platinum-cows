const N=["No answer","Walking","Standing","Feeding, head up","Feeding, head down","Licking","Drinking","Lying"],$=i=>document.getElementById(i);
const col=k=>k?getComputedStyle(document.body).getPropertyValue("--c"+k).trim():"#555";
let D,i=0,cow=0,play=null,view="budget",reveal=false,img=new Image,drawn=-1;
const src=(c,t)=>["unknown","observed","inferred"][D.src[c][t]],pct=x=>x==null?"n/a":(x).toFixed(3);
const mins=s=>s<90?`${Math.round(s)} s`:`${Math.round(s/60)} min`;
fetch("data.json").then(r=>r.json()).then(d=>{D=d;boot()}).catch(e=>{$("banner").textContent="No exported predictions found. Run: python -m cowcam report"});
function boot(){
  document.body.classList.toggle("synthetic",D.synthetic);
  $("banner").textContent=D.synthetic?"SYNTHETIC DEMO: drawn shapes, not cows. Produces no research score.":"SIMULATED budget camera on research footage (MmCows, CC BY-NC-SA). Recorded replay, not live.";
  const m=D.score;$("score-mini").textContent=m?`Camera, all 16 cows: ${pct(m.B)}   Paired ten: camera ${pct(m.C)}, collar ${pct(m.sensor)}`:"No research score";
  if(!D.native)$("swap").hidden=true;
  D.cows.forEach((c,k)=>{const l=document.createElement("li");l.role="option";l.id="cow"+k;l.innerHTML="<i></i><b></b><span></span><small></small>";l.children[1].textContent="Cow "+c;l.onclick=()=>{cow=k;reveal=false;draw()};$("cows").append(l)});
  $("legend").innerHTML=N.slice(1).map((n,k)=>`<span><i style="background:${col(k+1)}"></i>${n}</span>`).join("");
  const q=new URLSearchParams(location.search);if(q.get("t"))i=Math.max(0,D.t.findIndex(x=>x>=+q.get("t")));if(q.get("cow"))cow=Math.max(0,D.cows.indexOf(+q.get("cow")));if(q.get("reveal"))reveal=true;
  size();draw();window.ready=true}
function size(){const l=$("lines");l.width=l.clientWidth*devicePixelRatio;l.height=96*devicePixelRatio}
addEventListener("resize",()=>{size();lines()});
function seek(k){i=Math.max(0,Math.min(D.t.length-1,k));draw()}
function draw(){
  $("stamp").innerHTML=`${D.local[i]} <small>${D.date}, one frame every ${D.cadence} s</small>`;$("viewtag").textContent=view=="budget"?(D.synthetic?"Synthetic scene":"Simulated 1080p budget camera"):"Native 4480 x 2800 (for viewers only; the budget model never sees it)";
  const want=i,im=new Image;im.onload=()=>{if(want==i){img=im;frame()}};im.src=`frame/${view}/${D.t[i]}.jpg`;
  D.cows.forEach((c,k)=>{const l=$("cow"+k),p=D.cam[k][i],s=src(k,i);l.setAttribute("aria-selected",k==cow);const b=l.children[0];b.className=s;b.style.background=col(p);if(s!="unknown")b.style.borderColor=col(p);else b.style.borderColor="";
    l.children[2].textContent=N[p];l.children[3].textContent=s=="observed"?`${Math.round(D.conf[k][i])}%`:s=="inferred"?"not identified":"lost";l.title=s=="observed"?"Seen now":`Last identified ${D.never[k][i]?"never in this segment":mins(D.age[k][i])+" ago"}`});
  $("cows").setAttribute("aria-activedescendant","cow"+cow);
  const p=D.cam[cow][i],s=src(cow,i);$("fname").textContent="Cow "+D.cows[cow];
  $("fsay").textContent=s=="observed"?`Camera sees: ${N[p]} (${Math.round(D.conf[cow][i])}% confident)`:s=="inferred"?`Not identified in this frame. Inferred: ${N[p]}. ${D.never[cow][i]?"Not yet identified in this segment":"Last identified "+mins(D.age[cow][i])+" ago"}`:"Lost: the camera gives no answer";
  const h=D.truth[cow][i];$("fref").textContent=reveal?`Human label: ${h?N[h]:"out of the pen"}${D.sensor[cow]?`.  Collar sensor: ${N[D.sensor[cow][i]]}`:""}`:"What is she doing? Guess, then reveal.";
  $("reveal").setAttribute("aria-pressed",reveal);$("reveal").textContent=reveal?"Hide human label":"Reveal human label";lines();drawn=i}
function frame(){const v=$("view"),g=v.getContext("2d");g.fillStyle="#000";g.fillRect(0,0,1920,1080);
  if(view=="native"){g.drawImage(img,96,0,1728,1080)}else g.drawImage(img,0,0,1920,1080);
  g.font="600 24px system-ui";g.textBaseline="bottom";
  D.cows.forEach((c,k)=>{const b=D.box[k][i];if(!b)return;const p=D.cam[k][i],sel=k==cow,w=b[2]-b[0],h=b[3]-b[1];g.lineWidth=sel?6:3;g.strokeStyle="#000a";g.strokeRect(b[0],b[1],w,h);g.lineWidth=sel?4:2;g.strokeStyle=sel?"#fff":col(p);g.strokeRect(b[0],b[1],w,h);
    const t=sel?`${c} ${N[p]}`:`${c}`,tw=g.measureText(t).width+12;g.fillStyle=sel?"#fff":"#000c";g.fillRect(b[0],b[1]-30,tw,30);g.fillStyle=sel?"#111":"#fff";g.fillText(t,b[0]+6,b[1]-2)});
  if(!D.box[cow][i]&&src(cow,i)!="unknown"){let j=i;while(j>=0&&!D.box[cow][j]&&D.seg[j]==D.seg[i])j--;const b=j>=0&&D.seg[j]==D.seg[i]&&D.box[cow][j];if(b){g.setLineDash([12,9]);g.lineWidth=4;g.strokeStyle="#fff";g.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);g.setLineDash([]);const t=`Cow ${D.cows[cow]} last seen here`;g.fillStyle="#fff";g.fillRect(b[0],b[1]-30,g.measureText(t).width+12,30);g.fillStyle="#111";g.fillText(t,b[0]+6,b[1]-2)}}}
const SPAN=240;function win(){const a=Math.max(0,Math.min(D.t.length-SPAN,i-SPAN/2));return[a,Math.min(D.t.length,a+SPAN)]}
function lines(){const l=$("lines"),g=l.getContext("2d"),r=devicePixelRatio,W=l.width/r;g.setTransform(r,0,0,r,0,0);g.clearRect(0,0,W,96);const[a,b]=win(),w=W/(b-a);
  const row=(f,y,hollow)=>{for(let k=a;k<b;k++){const v=f(k);if(!v)continue;g.globalAlpha=hollow&&hollow(k)?.4:1;g.fillStyle=col(v);g.fillRect((k-a)*w,y,w+.4,20)}g.globalAlpha=1};
  g.fillStyle="#ffffff10";[3,29,55].forEach(y=>g.fillRect(0,y,W,20));row(k=>D.cam[cow][k],3,k=>D.src[cow][k]==2);if(D.sensor[cow])row(k=>D.sensor[cow][k],29);else{g.fillStyle="#a6a6a6";g.font="13px system-ui";g.fillText("This cow wore no research sensor",8,43)}
  if(reveal)row(k=>D.truth[cow][k],55);else{g.fillStyle="#a6a6a6";g.font="13px system-ui";g.fillText("Hidden until you reveal it",8,69)}
  g.fillStyle="#a6a6a6";g.font="12px system-ui";let lx=-99;for(let k=a;k<b;k++)if(D.t[k]%600<15&&(k-a)*w-lx>70&&(k-a)*w<W-40){lx=(k-a)*w;g.fillText(D.local[k].slice(0,5),lx,91);g.fillRect(lx,77,1,4)}
  g.fillStyle="#fff";g.fillRect((i-a+.5)*w-1,0,2,78);l.setAttribute("aria-valuetext",D.local[i])}
function at(e){const[a,b]=win(),q=$("lines").getBoundingClientRect();return Math.floor(a+(e.clientX-q.left)/q.width*(b-a))}
$("lines").onmousemove=e=>{const k=Math.max(0,Math.min(D.t.length-1,at(e))),t=$("tip");t.style.display="block";t.style.left=Math.min(innerWidth-330,e.clientX+12)+"px";t.style.top=e.clientY-64+"px";t.textContent=`${D.local[k]}  camera: ${N[D.cam[cow][k]]}${D.src[cow][k]==2?" (inferred)":""}${D.sensor[cow]?", collar: "+N[D.sensor[cow][k]]:""}${reveal?", human: "+(D.truth[cow][k]?N[D.truth[cow][k]]:"out of pen"):""}`};
$("lines").onmouseleave=()=>$("tip").style.display="none";$("lines").onclick=e=>seek(at(e));
$("view").onclick=e=>{const q=$("view").getBoundingClientRect(),s=Math.min(q.width/1920,q.height/1080),x=(e.clientX-q.left-(q.width-1920*s)/2)/s,y=(e.clientY-q.top-(q.height-1080*s)/2)/s;let best=-1,ar=1e12;D.cows.forEach((c,k)=>{const b=D.box[k][i];if(b&&x>b[0]&&x<b[2]&&y>b[1]&&y<b[3]&&(b[2]-b[0])*(b[3]-b[1])<ar){ar=(b[2]-b[0])*(b[3]-b[1]);best=k}});if(best>=0){cow=best;reveal=false;draw()}};
function toggle(){if(play){clearInterval(play);play=null}else play=setInterval(()=>i+1<D.t.length?seek(i+1):toggle(),1000/+$("speed").value);$("play").textContent=play?"Pause":"Play";$("play").setAttribute("aria-pressed",!!play)}
function disagree(){for(let s=1;s<=D.t.length;s++){const k=(i+s)%D.t.length;for(let c=0;c<D.cows.length;c++){const h=D.truth[c][k],o=D.sensor[c]?D.sensor[c][k]:0;if(h&&D.cam[c][k]&&(o?o!=D.cam[c][k]:h!=D.cam[c][k])&&!(k==i&&c==cow)){cow=c;reveal=false;seek(k);return}}}}
$("play").onclick=toggle;$("prev").onclick=()=>seek(i-1);$("next").onclick=()=>seek(i+1);$("dis").onclick=disagree;$("speed").onchange=()=>{if(play){toggle();toggle()}};
$("reveal").onclick=()=>{reveal=!reveal;draw()};$("swap").onclick=()=>{view=view=="budget"?"native":"budget";$("swap").textContent=view=="budget"?"Switch to native view":"Switch to budget view";draw()};
$("card").onclick=()=>{card();$("dlg").showModal()};$("close").onclick=()=>$("dlg").close();
addEventListener("keydown",e=>{if($("dlg").open||/SELECT|BUTTON/.test(e.target.tagName)&&(e.key==" "||e.key=="Enter"))return;const k={" ":toggle,ArrowRight:()=>seek(i+1),ArrowLeft:()=>seek(i-1),ArrowDown:()=>{cow=(cow+1)%D.cows.length;reveal=false;draw()},ArrowUp:()=>{cow=(cow+D.cows.length-1)%D.cows.length;reveal=false;draw()},n:disagree,r:()=>$("reveal").click(),v:()=>D.native&&$("swap").click(),s:()=>$("card").click()}[e.key];if(k&&e.target.tagName!="SELECT"){e.preventDefault();k()}});
function card(){const m=D.score,e=$("sc");if(!m){e.innerHTML="<h2>No research score</h2><p>This is the synthetic demo. It cannot earn a tier.</p>";return}
  const bar=(v,c)=>`<div class="bar ${c}" style="width:${Math.max(.5,v*100)}%"></div>`;
  e.innerHTML=`<h2>${m.headline}</h2><p>${m.explain}</p><div class="facts"><div><b>${pct(m.B)}</b><span>Camera, all 16 cows</span></div><div><b>${pct(m.C)}</b><span>Camera, paired ten cows</span></div><div><b>${pct(m.sensor)}</b><span>Collar sensor, same cows and times</span></div><div><b>${m.delta>=0?"+":""}${pct(m.delta)}</b><span>Camera minus collar, 95% interval ${pct(m.ci[0])} to ${pct(m.ci[1])}</span></div></div>
  <table><thead><tr><th>Behaviour (paired ten cows)</th><th style="width:44%"><i class="b1 bar" style="display:inline-block;width:10px"></i> Camera &nbsp; <i class="b2 bar" style="display:inline-block;width:10px"></i> Collar sensor</th><th>Camera F1</th><th>Sensor F1</th><th>Cow-times</th></tr></thead><tbody>${m.classes.map((c,k)=>`<tr><td>${N[k+1]}</td><td>${bar(c.cam,"b1")}${bar(c.sensor,"b2")}</td><td>${pct(c.cam)}</td><td>${pct(c.sensor)}</td><td>${c.n.toLocaleString()}</td></tr>`).join("")}</tbody></table>
  <p style="margin-top:14px">${m.notes}</p>`}
