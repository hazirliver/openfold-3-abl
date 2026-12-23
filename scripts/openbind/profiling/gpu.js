(()=>{
const profiles=data.device,names=data.deviceNames, ids=Object.keys(names);
const sel=$('capture'),base=$('baseline'),step=$('gstep'),ms=n=>(n/1e6).toLocaleString('en-US',{maximumFractionDigits:3})+' ms',pct=x=>(100*x).toFixed(1)+'%',signed=n=>(n>0?'+':'')+ms(n);
for(const k of ids)sel.add(new Option(names[k]+' · '+k,k));
let span=0,offset=0,total=0,bins=[],windows=[],root,focus,areas=[],hit=0,leaves=[];
const palette=['#157f78','#266cb3','#814db2','#d58a20','#c84e20'];
function prepare(id,h){
 const el=$(id),width=Math.max(810,el.parentElement.clientWidth),scale=devicePixelRatio||1;
 el.width=width*scale;el.height=h*scale;el.style.width=width+'px';el.style.height=h+'px';
 const ctx=el.getContext('2d');ctx.scale(scale,scale);ctx.font='13px system-ui';ctx.textBaseline='middle';
 return [ctx,width];
}
function setup(){
 const id=sel.value,op=id==='T01';
 $('timing').hidden=$('stepLabel').hidden=op;
 step.replaceChildren(new Option('All',''));
 if(!op)for(const u in profiles[id])step.add(new Option(u,u));
 base.replaceChildren(new Option('No comparison',''));
 for(const k of ids.slice(0,5))if(k!==id)base.add(new Option(names[k],k));
 $('baselineLabel').hidden=!ids.slice(0,5).includes(id);
 updateView();
}
function entry(name,parent){return {name,parent,now:0,old:0,children:new Map(),depth:parent?parent.depth+1:0}}
function path(n){const s=[];while(n.parent){s.unshift(n.name);n=n.parent}return s.join(' → ')}
function updateView(){
 const id=sel.value,op=id==='T01',diff=!!base.value;
 root=focus=entry('All GPU work',null);leaves=[];windows=[];bins=[];total=0;
 const keys=op?[]:step.value?[step.value]:Object.keys(profiles[id]);
 function add(stack,value,field){
  let n=root;n[field]+=value;
  for(const label of stack){
   if(!n.children.has(label))n.children.set(label,entry(label,n));
   n=n.children.get(label);n[field]+=value;
  }
  n.terminal=true;
 }
 if(op){for(const [s,t] of profiles[id])add(s,t,'now')}
 for(const u of keys){
  const w=profiles[id][u],calls=new Map(w.launch.map(row=>[row[0],row]));
  windows.push({u,start:total});
  w.bins.forEach((values,k)=>bins.push({u,a:total+k*1e7,b:total+Math.min(w.wall,(k+1)*1e7),values,call:calls.get(k),origin:total,stacks:w.stacks}));
  total+=w.wall;
  for(const [s,t] of w.stacks)add(s,t,'now');
  if(diff)for(const [s,t] of profiles[base.value][u].stacks)add(s,t,'old');
 }
 function weigh(n){
  if(!n.children.size){n.size=diff?Math.max(n.old,n.now):n.now;leaves.push(n)}
  else n.size=Array.from(n.children.values()).reduce((sum,c)=>sum+weigh(c),0);
  return n.size;
 }
 weigh(root);
 $('ginfo').textContent=op?'PyTorch captured update 236 on rank 0. '+ms(root.now)+' of kernel work. This heavily instrumented run is for operator attribution only.':
  names[id]+' · '+keys.length+' update'+(keys.length===1?'':'s')+' · '+(total/1e9).toFixed(2)+' s elapsed · '+pct(bins.reduce((s,b)=>s+b.values[0],0)/total)+' GPU busy · '+ms(root.now/keys.length)+' GPU work per update'+(diff?' ('+signed((root.now-root.old)/keys.length)+' vs '+names[base.value]+')':'');
 $('ftitle').textContent=diff?'Differential flamegraph · '+names[id]+' versus '+names[base.value]:'GPU flamegraph · '+names[id];
 $('fhow').innerHTML=diff?'<b style="color:#1265a9">Blue means less work</b> in the selected profile. <b style="color:#ad421f">Orange means more.</b> Each path uses the larger of its two times for width so paths that disappeared stay visible. Parent widths sum those maxima. Gray indicates similar time.':'Width measures summed '+(op?'kernel':'GPU activity')+' duration across the selection. Concurrent work counts separately. Color distinguishes branches.';
 $('glimit').textContent=op?'Paths follow CPU scopes open at the CUDA runtime call linked to each kernel. OF3 marks model ranges. Missing scopes stay unassigned. Names omit C++ templates.':'Model markers on the launching thread lead to kernels, memory operations or NCCL communication. No enclosing marker means the model phase is unknown. Block numbers are grouped as *. Different kernel names can represent equivalent work. Compare parent branches as well as leaves.';
 offset=0;span=total;hit=0;
 if(!op)timeline();
 draw();
}
function inspect(t){
 let l=0,r=bins.length-1;
 while(l<r){let m=(l+r)>>1;if(bins[m].b<=t)l=m+1;else r=m}
 const b=bins[l],c=b.call;
 $('event').textContent='Update '+b.u+' · '+(b.a/1e9).toFixed(3)+'–'+(b.b/1e9).toFixed(3)+' s · '+pct(b.values[0]/(b.b-b.a))+' active · '+ms(b.values[4])+' input wait. '+(c?'CPU launch at '+ms(b.origin+c[2])+' → GPU at '+ms(b.origin+c[3])+' · '+ms(c[4])+' in this update · '+b.stacks[c[1]][0].join(' → '):'No linked activity started in this bin.');
}
function timeline(){
 const [ctx,w]=prepare('lanes',226),left=142,width=w-left-36,x=t=>left+width*(t-offset)/span;
 $('pan').disabled=span===total;$('pan').value=span===total?0:1000*offset/(total-span);
 $('closer').disabled=span<=1e8;$('wider').disabled=span>=total;
 const tracks=['Any GPU activity','Compute kernels','NCCL exchange','Copy / memory set','CPU input wait'];
 tracks.forEach((s,i)=>{
  const y=27+31*i;ctx.fillStyle='#14374d';ctx.fillText(s,0,y+12);
  ctx.fillStyle='#eef3f6';ctx.fillRect(left,y,width,24);
  const pixels=new Float64Array(width);
  for(const b of bins){
   if(b.b<=offset||b.a>=offset+span||!b.values[i])continue;
   const a=Math.max(0,x(b.a)-left),end=Math.min(width,x(b.b)-left);
   for(let j=Math.floor(a);j<end;j++)pixels[j]+=(Math.min(j+1,end)-Math.max(j,a))*b.values[i]/(b.b-b.a);
  }
  ctx.fillStyle=palette[i];
  pixels.forEach((f,j)=>{if(f>0){ctx.globalAlpha=Math.sqrt(Math.min(1,f));ctx.fillRect(left+j,y,1,24)}});ctx.globalAlpha=1;
 });
 ctx.fillStyle='#14374d';ctx.strokeStyle='#708896';
 for(const {u,start} of windows){
  if(start<offset||start>=offset+span)continue;
  const a=x(start);ctx.fillText(u,a+3,12);ctx.beginPath();ctx.moveTo(a,24);ctx.lineTo(a,180);ctx.stroke();
 }
 ctx.fillText('Elapsed seconds',0,202);
 for(let i=0;i<=6;i++)ctx.fillText(((offset+span*i/6)/1e9).toFixed(3),left+width*i/6-20,202);
 $('lanes').onmousemove=$('lanes').onclick=e=>{hit=offset+span*Math.max(0,Math.min(1,(e.offsetX-left)/width));inspect(hit)};
 inspect(Math.max(offset,Math.min(offset+span,hit)));
}
function zoom(factor){
 const mid=offset+span/2;
 span=Math.max(1e8,Math.min(total,span*factor));offset=Math.max(0,Math.min(total-span,mid-span/2));timeline();
}
$('closer').onclick=()=>zoom(.5);$('wider').onclick=()=>zoom(2);$('whole').onclick=()=>zoom(Infinity);
$('pan').oninput=()=>{offset=(total-span)*$('pan').value/1000;timeline()};
function describe(n){
 return (path(n)||n.name)+' · '+ms(n.now)+(base.value?' vs '+ms(n.old)+' · change '+signed(n.now-n.old):' · '+pct(n.now/root.now)+' of GPU work');
}
function draw(){
 const q=$('gsearch').value.toLowerCase().trim(),diff=!!base.value;
 const match=leaves.filter(n=>path(n).toLowerCase().includes(q));
 $('gmatch').textContent=match.length+' matching paths · '+ms(match.reduce((s,n)=>s+n.now,0));
 $('glist').replaceChildren();
 for(const n of match.sort((a,b)=>diff?Math.abs(b.now-b.old)-Math.abs(a.now-a.old):b.now-a.now)){
  const button=document.createElement('button');button.textContent=describe(n);button.onclick=()=>{focus=n.parent;draw()};$('glist').append(button);
 }
 const h=32*(1+Math.max(...leaves.map(n=>n.depth))),[ctx,w]=prepare('gflame',h);
 areas=[];$('gup').disabled=!focus.parent;$('gdetail').textContent=describe(focus);
 function render(n,x,width,tint){
  const y=h-(n.depth+1)*32,d=(n.now-n.old)/n.size;
  const highlight=q&&path(n).toLowerCase().includes(q);
  ctx.fillStyle=diff?(Math.abs(d)<.015?'#e4e9eb':'hsl('+(d>0?17:205)+' 77% '+(91-34*Math.min(1,Math.abs(d)))+'%)'):'hsl('+tint+' 58% '+(85-n.depth%5*5)+'%)';
  if(highlight&&!diff)ctx.fillStyle='#ffd064';
  ctx.fillRect(x,y,Math.max(.1,width-1),30);
  if(highlight&&width>2){ctx.strokeStyle='#703aba';ctx.strokeRect(x+1,y+1,width-2,28)}
  ctx.fillStyle='#102d41';
  const short=n.name+'   '+(diff?signed(n.now-n.old):pct(n.now/root.now));
  const label=ctx.measureText(short).width+12<width?short:n.name;
  if(ctx.measureText(label).width+10<width)ctx.fillText(label,x+5,y+15);
  areas.push({n,x,y,width});
  if(n.depth<focus.depth)return;
  let left=x;
  for(const [i,c] of [...n.children.values()].sort((a,b)=>b.size-a.size).entries()){
   const size=width*c.size/n.size;
   render(c,left,size,(tint+53*i+9)%360);left+=size;
  }
 }
 for(let n=focus;n;n=n.parent)render(n,0,w,185);
 const frame=e=>areas.find(a=>a.x<=e.offsetX&&e.offsetX<a.x+a.width&&a.y<=e.offsetY&&e.offsetY<a.y+31)?.n;
 $('gflame').onmousemove=e=>{$('gdetail').textContent=describe(frame(e)||focus)};
 $('gflame').onclick=e=>{focus=frame(e)||focus;draw()};
}
$('groot').onclick=()=>{focus=root;draw()};$('gup').onclick=()=>{focus=focus.parent||root;draw()};
sel.onchange=setup;step.onchange=base.onchange=updateView;$('gsearch').oninput=draw;
window.addEventListener('resize',()=>{if(total)timeline();draw()});setup();
})();
