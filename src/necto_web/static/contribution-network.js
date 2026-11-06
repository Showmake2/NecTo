'use strict';
function clearContributionNetwork(){
  for(const shape of state.contributionShapes||[])state.viewer?.removeShape(shape);
  for(const label of state.contributionLabels||[])state.viewer?.removeLabel(label);
  state.contributionShapes=[];state.contributionLabels=[];
  $('networkLegend').hidden=true;
}
function networkActive(){return !!(state.explanation&&$('showContributionLinks').checked);}
function paintContributionNetwork(){
  clearContributionNetwork();
  if(!networkActive()||!state.viewer)return;
  const e=state.explanation,v=state.viewer,L=NecToLinks;
  const focus=[...(state.focusedContribution||[])];
  const scope=e.task==='ppi'?$('linkScope').value:'all';
  const graph=L.select(e,state.structure,{limit:$('linkLimit').value,filter:$('linkFilter').value,scope,focus});
  $('networkLegend').hidden=false;$('contributionViewerKey').hidden=true;document.querySelector('.viewer-legend').hidden=true;
  $('clearLinkFocus').hidden=!focus.length;
  $('linkStatus').textContent=(focus.length?'Focused · ':'')+graph.edges.length+' / '+graph.eligible+' '+(scope==='cross'?'cross-partner':scope==='within'?'within-partner':'')+' pair terms'+(graph.missing?' · '+graph.missing+' without Cα coordinates':'');
  const rep=$('representation').value;
  v.setStyle({},rep==='cartoon'?{cartoon:{color:'#d0e4e8',opacity:.82}}:rep==='line'?{line:{color:L.colors.neutral}}:{stick:{radius:.12,color:L.colors.neutral}});
  if(e.task==='ppi'){
    const partnerA=$('leftChain').value,partnerB=$('rightChain').value;
    for(const [chain,color] of [[partnerA,'#a3ced5'],[partnerB,'#c7badd']])v.setStyle({chain},rep==='cartoon'?{cartoon:{color,opacity:.82}}:rep==='line'?{line:{color}}:{stick:{radius:.12,color}});
    $('partnerAKey').textContent='Partner A · '+(partnerA.trim()||'_');
    $('partnerBKey').textContent='Partner B · '+(partnerB.trim()||'_');
    const mutationCount=c=>e.residues.filter(r=>r.chain===c&&r.mutated).length;
    $('partnerMutationNote').textContent='A: '+mutationCount(partnerA)+' mutated · B: '+mutationCount(partnerB)+' mutated';
  }
  v.setStyle({resn:['HOH','WAT']},{});
  const visible=new Set([...graph.mutated,...focus]);
  graph.edges.forEach(p=>{visible.add(p.left);visible.add(p.right);});
  for(const r of e.residues){
    if(!visible.has(r.residue_id))continue;
    const original=state.structure.residues.find(x=>x.id===r.residue_id);if(!original)continue;
    const color=r.mutated?L.colors.mutation:L.color(r,e),radius=focus.includes(r.residue_id)?.25:.19;
    v.setStyle({serial:original.atoms},rep==='line'?{line:{color},stick:{color,radius}}:{cartoon:{color},stick:{color,radius}});
    if(focus.includes(r.residue_id))v.addStyle({serial:original.atoms},{sphere:{color,scale:.23}});
  }
  const maximum=Math.max(L.EPS,...graph.edges.map(p=>Math.abs(L.objective(p,e))));
  for(const p of graph.edges){
    const start=graph.points.get(p.left),end=graph.points.get(p.right),color=L.color(p,e);
    const favorable=L.objective(p,e)>0,radius=.075+.10*Math.sqrt(Math.abs(L.objective(p,e))/maximum);
    const callback=()=>{focusContribution([p.left,p.right],p.left_label+' ↔ '+p.right_label,{scroll:false});$('focusDetail').textContent=(p.cross_partner?'Cross-partner · ':'')+(favorable?'Favorable':'Unfavorable')+' pair · raw Δ '+signed(p.total);};
    const point=t=>({x:start.x+(end.x-start.x)*t,y:start.y+(end.y-start.y)*t,z:start.z+(end.z-start.z)*t});
    const parts=favorable?1:Math.min(12,Math.max(3,Math.ceil(Math.hypot(end.x-start.x,end.y-start.y,end.z-start.z)/1.3)));
    for(let i=0;i<parts;i++)state.contributionShapes.push(v.addCylinder({start:point(i/parts),end:point((i+(favorable?1:.62))/parts),radius,color,fromCap:1,toCap:1,clickable:true,callback}));
  }
  {
    const labels=[...graph.mutated,...focus,...($('linkLabels').checked?graph.edges.flatMap(p=>[p.left,p.right]):[])];
    for(const id of [...new Set(labels)].slice(0,8)){
      const r=e.residues.find(x=>x.residue_id===id),position=graph.points.get(id);if(!r||!position)continue;
      const color=r.mutated?L.colors.mutation:L.color(r,e);
      state.contributionLabels.push(v.addLabel(r.label+(r.mutated?' → '+r.mutant:''),{position,font:'Arial',fontSize:11,fontColor:color,backgroundColor:'#ffffff',backgroundOpacity:.88,borderThickness:0,inFront:true}));
    }
  }
}
function networkChanged(){
  $('linkOptions').hidden=!$('showContributionLinks').checked;
  $('quickHeatmap').disabled=$('showContributionLinks').checked;
  $('showContributions').disabled=$('showContributionLinks').checked;
  renderQuickContributions();styleViewer();
}
$('showContributionLinks').onchange=networkChanged;
for(const id of ['linkLimit','linkFilter','linkLabels'])$(id).onchange=styleViewer;
$('linkScope').onchange=()=>{state.focusedContribution=new Set();state.located=new Set();state.atomSerials=[];$('focusCard').hidden=true;styleViewer();syncQuickFocus();renderSequence();updateControls();};
$('clearLinkFocus').onclick=()=>{state.focusedContribution=new Set();state.located=new Set();state.atomSerials=[];$('focusCard').hidden=true;styleViewer();syncQuickFocus();renderSequence();updateControls();state.viewer?.zoomTo();state.viewer?.render();};
