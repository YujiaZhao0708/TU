'use strict';
const repo = 'https://github.com/YujiaZhao0708/TU/blob/main/';
const byId = id => document.getElementById(id);
const methods = [
  {section:'§3.3.1–3.3.2',flow:['Research context','Draft / Improve / Debug','Distinct candidates'],title:'A common entry into different search spaces.',description:'The domain parses a proposal into a native candidate, an identity key, and its size. Draft explores alternatives, Improve revises a parent, and Debug uses recorded failures for bounded repair. Identity and optional behavioral or semantic checks screen redundant candidates.',source:'TU/search/operators.py'},
  {section:'§3.4.1 · EQS. (7)–(9)',flow:['Verify','Screen','Full'],title:'Spend experimental effort progressively.',description:'Domain-defined stages check feasibility, run inexpensive screening experiments, and apply full search-time evaluation. Every executed stage records validity, objective values, diagnostics, and measured cost. Failed gates stop progression; a finite returned objective is required for archival.',source:'TU/search/cascade.py'},
  {section:'§3.3.2 / §3.4.2',flow:['Feature-cell archive','Parent selection','Evidence-guided revision'],title:'Keep useful alternatives in the search.',description:'Candidates compete within feature cells, preserving alternatives across structural or behavioral regions. Rank-based parent sampling favors stronger candidates while retaining exploration. Optional island migration and experimental diagnostics support further refinement.',source:'TU/search/database.py'},
  {section:'§3.5',flow:['Freeze candidate','Separate assessment','Scientific interpretation'],title:'Separate search from final assessment.',description:'Where independent assessment protocols are available, candidate structure or control logic is frozen before exposure to test conditions. Performance and scientific interpretation remain tied to the assessment protocol. The selected release includes the holdout declaration, but not the complete final-validation pipelines.',source:'TU/search/domain.py'}
];
function tabGroup(selector, update, vertical=false){
  const tabs=[...document.querySelectorAll(selector)];
  function activate(index,focus=false){
    tabs.forEach((tab,i)=>{tab.setAttribute('aria-selected',String(i===index));tab.tabIndex=i===index?0:-1;tab.classList.toggle('active',i===index);});
    update(index);if(focus)tabs[index].focus();
  }
  tabs.forEach((tab,index)=>{
    tab.addEventListener('click',()=>activate(index));
    tab.addEventListener('keydown',event=>{
      let next=null;
      if(event.key==='ArrowRight'||(vertical&&event.key==='ArrowDown'))next=(index+1)%tabs.length;
      if(event.key==='ArrowLeft'||(vertical&&event.key==='ArrowUp'))next=(index+tabs.length-1)%tabs.length;
      if(event.key==='Home')next=0;if(event.key==='End')next=tabs.length-1;
      if(next!==null){event.preventDefault();activate(next,true);}
    });
  });
}
tabGroup('.method-tab',index=>{
  const m=methods[index];byId('method-section').textContent='MANUSCRIPT '+m.section;
  ['a','b','c'].forEach((key,i)=>byId('flow-'+key).textContent=m.flow[i]);
  byId('method-title').textContent=m.title;byId('method-description').textContent=m.description;
  byId('method-source').href=repo+m.source;byId('method-source').querySelector('code').textContent=m.source;
  byId('method-panel').setAttribute('aria-labelledby','method-'+index);
},true);

const research=[
  {type:'SYMBOLIC MODEL DISCOVERY',title:'Interpretable dynamics,\ndiscovered through search.',description:'TU explores analytical car-following expressions and evaluates them through calibration and trajectory integration. TU-ARS combines asymmetric relative-speed responses with critical-spacing regulation.',value:'7.04',unit:'m',metric:'Mean spacing RMSE\nFour NGSIM configurations',caveat:'The fitted asymmetry is descriptive. Causal interpretation and collision-free guarantees require separate investigation.',source:'ngsim.py',image:'tu-search',alt:'The common search protocol connects symbolic, neural, and control candidates to exploration, novelty screening and diversity archives.',caption:'Shared representation-agnostic search — manuscript Figure 3, p. 7.'},
  {type:'NEURAL PREDICTOR DEVELOPMENT',title:'Architecture exploration,\ngrounded in prediction.',description:'Executable neural candidates are trained and evaluated within a shared search procedure. TU explores vehicle forecasting on NGSIM, and motion-mode representation together with confidence assignment for multimodal OnSiteVRU prediction.',value:'2.45',unit:'m',metric:'Five-second RMSE\nTU-NGSIM · Table 4',caveat:'TU-VRU reports 0.805 w-mAP on OnSiteVRU. The two tasks use different metrics and protocols; final checkpoints are not part of this release.',source:'ngsim_nn.py',image:'tu-prediction',alt:'Neural architecture families, initial search milestones, parameter versus error comparisons, architectural features and extended search progress on NGSIM.',caption:'Neural trajectory search — manuscript Figure 8, p. 16. Initial and extended search results have distinct contexts.'},
  {type:'EXECUTABLE CONTROL PROGRAMS',title:'Adaptive timing for\nchanging traffic demand.',description:'TU searches for programs that map traffic observations to signal-timing decisions. The discovered controller combines queue- and arrival-based allocation with bounded cycle adaptation.',value:'3.7',unit:'%',metric:'Lower overall mean delay\n12 held-out configurations',caveat:'Peak and direction-swapping delay fall by 6.6% and 4.0%; flat-demand performance is comparable. A separate demand-reversal experiment reports 69.3% lower mean waiting time. Percentages follow the manuscript.',source:'signal.py',image:'tu-signal',alt:'Demand reversal, executed cycles, green allocations, queues, waiting accumulation and held-out comparisons showing demand-dependent adaptive signal performance.',caption:'Adaptive signal control — manuscript Figure 11, p. 21. Demand reversal and held-out outcomes are shown separately.'},
  {type:'NETWORK-LEVEL INTERVENTION',title:'Respond to disruption\nacross a traffic network.',description:'TU explores topology-conditioned incident responses and multi-dimensional interventions. The extended network comparison reports 41.0% lower mean delay than original timing; Wulinmen is assessed separately in TESS NG.',value:'41.0',unit:'%',metric:'Lower mean network delay\nExtended comparison · Table 7',caveat:'In the separate Wulinmen validation, joint search A7 reduces delay by 25.48% relative to A0 and recovers 42.49% of incident-induced delay loss. See the results notes for all reference strategies; Wulinmen runtime assets are omitted.',source:'network.py',image:'tu-wulinmen',alt:'Wulinmen incident network, five-dimensional control space, calibration and validation comparisons and incident-loss recovery.',caption:'Separate Wulinmen TESS NG study — manuscript Figure 13, p. 24. Its outcomes are distinct from the 41.0% extended-network result.'}
];
function lineText(el,text){el.replaceChildren(...text.split('\n').flatMap((line,i)=>i?[document.createElement('br'),document.createTextNode(line)]:[document.createTextNode(line)]));}
tabGroup('.research-tabs [role=tab]',index=>{
  const r=research[index];byId('research-type').textContent=r.type;lineText(byId('research-title'),r.title);byId('research-description').textContent=r.description;
  const unit=document.createElement('span');unit.textContent=r.unit;byId('research-value').replaceChildren(document.createTextNode(r.value),unit);
  lineText(byId('research-metric'),r.metric);byId('research-caveat').textContent=r.caveat;
  byId('research-source').href=repo+'TU/search/adapters/'+r.source;
  const path='assets/'+r.image+'.png'+(r.image==='tu-signal'?'?v=25':'');byId('research-image').src=path;byId('research-image').alt=r.alt;byId('research-image-link').href=path;byId('research-caption').textContent=r.caption;
  byId('research-panel').setAttribute('aria-labelledby','research-'+index);
});

const comparisons={
  reversal:{unit:'Mean waiting time · s/veh · lower is better',baseline:'Fixed timing',b:49.57,tu:'TU-Adaptive',t:15.23,delta:'69.3% lower',context:'Identical arrivals and a common clearance period. This is a specific demand-reversal experiment, not the held-out average.',source:'§4.4.2, Figure 11(h).',gain:true},
  holdout:{unit:'Overall mean delay · s/veh · lower is better',baseline:'Optimized fixed timing',b:6.93,tu:'TU-Adaptive',t:6.67,delta:'3.7% lower',context:'Across 12 held-out configurations with three seeds each. Peak and direction-swapping demand improve; flat-demand performance is comparable. The percentage follows the manuscript; plotted delays are rounded.',source:'§4.4.1–4.4.2, Figure 11(f–g).',gain:true},
  peak:{unit:'Peak-demand mean delay · s/veh · lower is better',baseline:'Optimized fixed timing',b:5.40,tu:'TU-Adaptive',t:5.04,delta:'6.6% lower',context:'Held-out peak-demand regime. The percentage is reported in the manuscript; the displayed delay values are rounded.',source:'§4.4.2, Figure 11(f–g).',gain:true},
  flat:{unit:'Flat-demand mean delay · s/veh · lower is better',baseline:'Optimized fixed timing',b:8.30,tu:'TU-Adaptive',t:8.30,delta:'Comparable performance',context:'Held-out flat-demand regime. Figure 11(g) labels this result as a tie; both plotted mean delays are 8.3 s/veh.',source:'§4.4.2, Figure 11(f–g).',gain:true},
  swap:{unit:'Swapping-demand mean delay · s/veh · lower is better',baseline:'Optimized fixed timing',b:8.80,tu:'TU-Adaptive',t:8.45,delta:'4.0% lower',context:'Held-out direction-swapping demand. This comparison is separate from the dedicated demand-reversal experiment, which reports mean waiting time.',source:'§4.4.2, Figure 11(f–g).',gain:true},
  incident:{unit:'Mean network delay · s/veh · lower is better',baseline:'Original timing',b:80,tu:'TU-Incident',t:47.20,delta:'41.0% lower',context:'Extended network-level comparison. Against the stronger program-search reference (51.60 s/veh), the reduction is about 8.5%. This is separate from Wulinmen.',source:'§4.5.2, Table 7.',gain:true},
  wulinmen:{unit:'Validation mean delay · s/veh · lower is better',baseline:'A0 · original timing',b:25.75,tu:'A7 · joint search',t:19.19,delta:'25.48% lower',context:'Calibrated Wulinmen network in TESS NG. A7 also recovers 42.49% of incident-induced delay loss. Table 8 reports 18.63 s/veh for numerical retiming A5, compared with 19.19 s/veh for A7.',source:'§4.5.3, Table 8.',gain:true}
};
byId('comparison').addEventListener('change',event=>{
  const c=comparisons[event.target.value];const max=Math.max(c.b,c.t);byId('chart-unit').textContent=c.unit;
  byId('baseline-name').textContent=c.baseline;byId('baseline-value').textContent=c.b.toFixed(2);byId('tu-name').textContent=c.tu;byId('tu-value').textContent=c.t.toFixed(2);
  byId('baseline-bar').style.width=(c.b/max*90)+'%';byId('tu-bar').style.width=(c.t/max*90)+'%';
  byId('chart-delta').textContent=c.delta;byId('chart-delta').style.color=c.gain?'var(--cyan)':'var(--gold)';
  byId('chart-context').textContent=c.context;byId('chart-source').textContent='Source: manuscript '+c.source;
  byId('bars').setAttribute('aria-label',`${c.unit}. ${c.baseline}: ${c.b.toFixed(2)}. ${c.tu}: ${c.t.toFixed(2)}.`);
});
byId('copy-citation').addEventListener('click',async()=>{
  try{await navigator.clipboard.writeText(byId('bibtex').textContent);byId('copy-citation').textContent='Copied';byId('copy-status').textContent='Citation copied to clipboard.';}
  catch{const sel=window.getSelection();const range=document.createRange();range.selectNodeContents(byId('bibtex'));sel.removeAllRanges();sel.addRange(range);byId('copy-citation').textContent='Text selected';byId('copy-status').textContent='Copy unavailable. Citation selected; use your browser copy command.';}
  setTimeout(()=>{byId('copy-citation').textContent='Copy citation';},2500);
});

// Conceptual illustration only. No measurements, experiment execution or tracking.
const canvas=byId('network'),ctx=canvas.getContext('2d');
const motionQuery=matchMedia('(prefers-reduced-motion: reduce)');
let paused=motionQuery.matches,visible=true,frame=null,lastTime=0,phase=0,w=0,h=0;
const paths=[
 [[-.1,.32],[.22,.32],[.37,.44],[.51,.44],[.69,.27],[1.1,.27]],
 [[-.1,.62],[.17,.62],[.39,.49],[.6,.49],[.83,.68],[1.1,.68]],
 [[.28,-.1],[.28,.25],[.44,.39],[.44,.62],[.27,.8],[.27,1.1]],
 [[.72,-.1],[.72,.3],[.57,.45],[.57,.65],[.78,.84],[.78,1.1]],
 [[-.1,.85],[.12,.85],[.34,.67],[.64,.67],[.83,.49],[1.1,.49]],
 [[-.1,.1],[.15,.1],[.37,.26],[.61,.26],[.83,.1],[1.1,.1]],
 [[.08,-.1],[.08,.48],[.22,.62],[.22,1.1]],
 [[.92,-.1],[.92,.43],[.83,.53],[.83,.83],[1.1,1.02]]
];
const colors=['#7bf4da','#82b4ff','#d0b1ff','#ffd391'];
function pointAt(path,progress){
 const lengths=path.slice(1).map((p,i)=>Math.hypot(p[0]-path[i][0],p[1]-path[i][1]));let distance=progress*lengths.reduce((a,b)=>a+b,0);
 for(let i=0;i<lengths.length;i++){if(distance<=lengths[i]){const t=distance/lengths[i];return[(path[i][0]+(path[i+1][0]-path[i][0])*t)*w,(path[i][1]+(path[i+1][1]-path[i][1])*t)*h];}distance-=lengths[i];}return[path.at(-1)[0]*w,path.at(-1)[1]*h];
}
function render(){
 if(!ctx||!w||!h)return;ctx.clearRect(0,0,w,h);
 const fade=ctx.createRadialGradient(w*.5,h*.48,10,w*.5,h*.48,w*.55);fade.addColorStop(0,'#183b4645');fade.addColorStop(1,'#0a101a00');ctx.fillStyle=fade;ctx.fillRect(0,0,w,h);
 ctx.fillStyle='#42607466';for(let x=18;x<w;x+=24)for(let y=20;y<h-40;y+=24){ctx.beginPath();ctx.arc(x,y,.65,0,Math.PI*2);ctx.fill();}
 paths.forEach((path,i)=>{ctx.beginPath();path.forEach((p,j)=>j?ctx.lineTo(p[0]*w,p[1]*h):ctx.moveTo(p[0]*w,p[1]*h));ctx.strokeStyle='#243d50';ctx.lineWidth=1.1;ctx.stroke();
  for(let car=0;car<3;car++){const t=(phase*(.022+i*.002)+car/3+i*.07)%1;const p=pointAt(path,t);ctx.shadowColor=colors[i%4];ctx.shadowBlur=9;ctx.fillStyle=colors[i%4];ctx.beginPath();ctx.arc(p[0],p[1],1.8,0,Math.PI*2);ctx.fill();ctx.shadowBlur=0;}
  path.slice(1,-1).forEach(p=>{ctx.strokeStyle='#43677c';ctx.fillStyle='#0b1823';ctx.beginPath();ctx.arc(p[0]*w,p[1]*h,3,0,Math.PI*2);ctx.fill();ctx.stroke();});
 });
 // Softly mask edges so the network settles into the page.
 ctx.globalCompositeOperation='destination-in';const mask=ctx.createRadialGradient(w*.5,h*.47,w*.18,w*.5,h*.47,w*.68);mask.addColorStop(0,'#000');mask.addColorStop(.65,'#000e');mask.addColorStop(1,'#0000');ctx.fillStyle=mask;ctx.fillRect(0,0,w,h);ctx.globalCompositeOperation='source-over';
}
function tick(time){frame=null;if(paused||!visible||document.hidden)return;if(lastTime)phase+=Math.min((time-lastTime)/1000,.1);lastTime=time;render();frame=requestAnimationFrame(tick);}
function syncAnimation(){if(frame!==null)cancelAnimationFrame(frame);frame=null;lastTime=0;render();if(!paused&&visible&&!document.hidden)frame=requestAnimationFrame(tick);}
function setPause(value){paused=value;document.documentElement.classList.toggle('motion-paused',paused);byId('motion').setAttribute('aria-pressed',String(paused));byId('motion').setAttribute('aria-label',paused?'Resume decorative animation':'Pause decorative animation');byId('motion').textContent=paused?'Resume motion':'Pause motion';syncAnimation();}
function resize(){const rect=canvas.getBoundingClientRect();w=rect.width;h=rect.height;const dpr=Math.min(window.devicePixelRatio||1,2);canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);if(ctx)ctx.setTransform(dpr,0,0,dpr,0,0);render();}
byId('motion').addEventListener('click',()=>setPause(!paused));motionQuery.addEventListener('change',event=>setPause(event.matches));document.addEventListener('visibilitychange',syncAnimation);
new ResizeObserver(resize).observe(canvas);new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;syncAnimation();},{threshold:0}).observe(canvas);setPause(paused);
const navLinks=[...document.querySelectorAll('.navigation nav a')];new IntersectionObserver(entries=>{for(const entry of entries)if(entry.isIntersecting)navLinks.forEach(link=>link.classList.toggle('current',link.hash==='#'+entry.target.id));},{rootMargin:'-20% 0px -60% 0px'}).observe(byId('overview'));
const sectionObserver=new IntersectionObserver(entries=>{for(const entry of entries)if(entry.isIntersecting)navLinks.forEach(link=>link.classList.toggle('current',link.hash==='#'+entry.target.id));},{rootMargin:'-15% 0px -65% 0px'});['framework','research','results','code'].forEach(id=>sectionObserver.observe(byId(id)));
