/* Fixed-context model attribution, not chemical bonds. No score is changed here. */
(function(root){
  'use strict';
  const EPS=1e-10;
  const colors={favorable:'#397fbb',unfavorable:'#d46b61',mutation:'#c79432',neutral:'#dce4e7'};
  function objective(row,e){return Number.isFinite(row.objective_contribution)?row.objective_contribution:(e.direction==='decrease'?-1:1)*row.total;}
  function color(row,e){const v=objective(row,e);return Math.abs(v)<=EPS?colors.neutral:v>0?colors.favorable:colors.unfavorable;}
  function anchors(structure){const out=new Map();for(const a of structure.atoms||[]){if(a.atom==='CA'&&Array.isArray(a.xyz)&&a.xyz.length===3&&a.xyz.every(Number.isFinite)&&!out.has(a.residue_id))out.set(a.residue_id,{x:a.xyz[0],y:a.xyz[1],z:a.xyz[2]});}return out;}
  function select(e,structure,{limit=12,filter='all',scope='all',focus=[]}={}){
    const points=anchors(structure),mutated=new Set(e.residues.filter(r=>r.mutated).map(r=>r.residue_id));
    let eligible=e.pairs.filter(p=>Number.isFinite(p.total)&&Math.abs(objective(p,e))>EPS&&(mutated.has(p.left)||mutated.has(p.right)));
    if(scope==='cross')eligible=eligible.filter(p=>p.cross_partner===true);
    if(scope==='within')eligible=eligible.filter(p=>p.cross_partner===false);
    if(filter!=='all')eligible=eligible.filter(p=>filter==='favorable'?objective(p,e)>EPS:objective(p,e)<-EPS);
    if(focus.length)eligible=eligible.filter(p=>focus.length===2?focus.includes(p.left)&&focus.includes(p.right):focus.includes(p.left)||focus.includes(p.right));
    eligible.sort((a,b)=>Math.abs(objective(b,e))-Math.abs(objective(a,e))||a.left.localeCompare(b.left)||a.right.localeCompare(b.right));
    const drawable=eligible.filter(p=>points.has(p.left)&&points.has(p.right));
    return {edges:drawable.slice(0,Math.max(1,Math.min(48,Number(limit)||12))),eligible:eligible.length,missing:eligible.length-drawable.length,points,mutated};
  }
  const api={colors,objective,color,anchors,select,EPS};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.NecToLinks=api;
})(typeof window==='undefined'?globalThis:window);
