'use strict';

window.NecToAtomInspector = (() => {
  const alphabet = 'ACDEFGHIKLMNPQRSTVWY';
  const colors = {positive:'#397fbb', negative:'#a75273', zero:'#82939b', target:'#c79432'};
  const panel = $('atomInspector');
  const targetSelect = $('atomTarget');
  const mutantSelect = $('atomMutant');
  let context, report, activeRow, request, alternatives, shapes = [], labels = [];

  const residueLabel = r => (r.chain.trim() || '_') + ':' + r.aa + r.number + r.icode;
  const atomLabel = r => (r.chain.trim() || '_') + ':' + r.residue + r.number + r.insertion + ' ' + r.atom_name;
  const sign = value => value > 0 ? 'positive' : value < 0 ? 'negative' : 'zero';
  const point = atom => ({x:atom.xyz[0], y:atom.xyz[1], z:atom.xyz[2]});

  function structureContext() {
    const left = $('leftChain').value;
    const right = $('rightChain').value;
    return state.task === 'ppi' && state.structure && left !== right && state.structure.chains.length >= 2
      ? JSON.stringify([state.structure.id,left,right]) : null;
  }

  function status(message, error = false) {
    $('atomStatus').textContent = message;
    $('atomStatus').hidden = !message;
    $('atomStatus').classList.toggle('atom-error',error);
  }

  function resetOutput() {
    request = report = activeRow = null;
    $('atomOutput').hidden = true;
    status('');
  }

  function clearDrawing() {
    if (state.viewer) {
      for (const shape of shapes) state.viewer.removeShape(shape);
      for (const label of labels) state.viewer.removeLabel(label);
    }
    shapes = [];
    labels = [];
  }

  function controls() {
    const configured = !!state.atomExplanations?.enabled;
    const enabled = configured && state.ready && !request && !state.busy && !state.explaining;
    $('atomOpen').hidden = !structureContext();
    $('atomOpen').disabled = !enabled;
    $('atomOpen').title = configured ? 'Inspect the interface score at heavy-atom resolution'
      : (state.atomExplanations?.reason || 'Atom contributions are unavailable on this server.');
    $('atomOpen').setAttribute('aria-expanded',String(!panel.hidden));
    targetSelect.disabled = mutantSelect.disabled = !enabled;
    $('atomRun').disabled = !enabled || !targetSelect.value || !mutantSelect.value;
    if (request) $('runButton').disabled = true;
  }

  function close(redraw = true) {
    const wasOpen = !panel.hidden;
    panel.hidden = true;
    context = null;
    alternatives = null;
    resetOutput();
    if (wasOpen) $('structureQuickLayout').classList.remove('has-quick','has-atom-inspector');
    clearDrawing();
    if (redraw && wasOpen) {
      updateControls();
      styleViewer();
    }
  }

  function sync() {
    if (context && context !== structureContext()) close(false);
    controls();
  }

  function makeOption(value, label) {
    const option = node('option',label);
    option.value = value;
    return option;
  }

  function refreshMutants(preferred) {
    const target = eligible().find(r => r.id === targetSelect.value);
    const ranked = alternatives || Array.from(alphabet)
      .filter(aa => aa !== target?.aa).map(aa => ({mutant:aa}));
    mutantSelect.replaceChildren(...ranked.map(row => makeOption(row.mutant,
      Number.isFinite(row.score) ? row.mutant+' '+signed(row.score,3) : row.mutant)));
    if (preferred && preferred !== target?.aa) mutantSelect.value = preferred;
  }

  function open() {
    if (!panel.hidden) {
      close();
      $('atomOpen').focus();
      return;
    }
    context = structureContext();
    if (!context || !state.atomExplanations?.enabled || state.busy || state.explaining) return;
    const residues = eligible();
    const selected = residues.find(r => state.selected.has(r.id));
    const exampleTarget = $('structureName').textContent === '2PTC'
      ? residues.find(r => r.id === 'I:15' && r.aa === 'K')
      : $('structureName').textContent === '7KQ1'
        ? residues.find(r => r.id === 'B:146' && r.aa === 'S') : null;
    const defaultTarget = selected || exampleTarget || residues[0];
    if (!defaultTarget) return;
    state.explanation = null;
    state.focusedContribution = new Set();
    state.located = new Set();
    state.atomSerials = [];
    $('quickPanel').hidden = $('explanationCard').hidden = $('focusCard').hidden = true;
    targetSelect.replaceChildren(...residues.map(r => makeOption(r.id,residueLabel(r))));
    targetSelect.value = defaultTarget.id;
    refreshMutants(defaultTarget === exampleTarget ? 'R' : null);
    panel.hidden = false;
    $('structureQuickLayout').classList.add('has-quick','has-atom-inspector');
    controls();
    styleViewer();
    state.viewer?.zoomTo();
    state.viewer?.render();
    targetSelect.focus({preventScroll:true});
  }

  function uploadAtom(row) {
    const matches = state.structure.atoms.filter(a => a.chain === row.chain
      && a.number === row.number && a.icode === row.insertion && a.atom === row.atom_name);
    if (row.serial != null) return matches.find(a => a.serial === row.serial);
    return matches.length === 1 ? matches[0] : undefined;
  }

  function showRow(row, zoom = true) {
    activeRow = row;
    for (const button of $('atomRows').querySelectorAll('button')) {
      const selected = button.dataset.atomKey === row.key;
      button.setAttribute('aria-pressed',String(selected));
      button.closest('tr').classList.toggle('focused',selected);
    }
    $('atomActiveName').textContent = atomLabel(row);
    $('atomActiveWT').textContent = signed(row.wt);
    $('atomActiveMut').textContent = signed(row.mutant);
    $('atomActiveDelta').textContent = signed(row.delta);
    $('atomActiveDelta').className = 'atom-'+sign(row.delta);
    $('atomActive').hidden = false;
    styleViewer();
    const target = targetAnchor();
    if (zoom && state.viewer && target && row.inputAtom) {
      state.viewer.zoomTo({serial:[target.serial,row.inputAtom.serial]},350);
      state.viewer.zoom(.66,350);
      state.viewer.render();
    }
  }

  function renderTable() {
    if (!report) return;
    const filter = $('atomSign').value;
    const search = $('atomFind').value.trim().toUpperCase();
    const rows = report.rows.filter(r => (filter === 'all' || sign(r.delta) === filter)
      && atomLabel(r).toUpperCase().includes(search));
    const max = report.rows.length ? Math.abs(report.rows[0].delta) : 0;
    const fragment = document.createDocumentFragment();
    for (const r of rows) {
      const line = node('tr');
      line.className = activeRow === r ? 'focused' : '';
      const identity = node('td');
      const button = node('button',atomLabel(r));
      button.type = 'button';
      button.dataset.atomKey = r.key;
      button.setAttribute('aria-pressed',String(activeRow === r));
      button.onclick = () => showRow(r);
      identity.append(button);
      const contribution = node('td',signed(r.delta),'atom-'+sign(r.delta));
      const bar = node('span',undefined,'atom-bar');
      bar.style.inlineSize = (max ? 30*Math.abs(r.delta)/max : 0)+'px';
      contribution.append(bar);
      line.append(identity,contribution);
      fragment.append(line);
    }
    $('atomRows').replaceChildren(fragment);
    $('atomCountShown').textContent = rows.length === report.rows.length
      ? rows.length+' modeled heavy atoms' : rows.length+' of '+report.rows.length+' modeled heavy atoms';
  }

  function applyResult(data, submittedTarget) {
    if (data.model !== 'BB150k' || data.readout !== 'I'
        || ![data.score,data.atom_sum,data.pair_sum].every(Number.isFinite) || !Array.isArray(data.rows)) {
      throw Error('The server did not return the verified interface explanation.');
    }
    const rows = data.rows.map((r,key) => {
      if (![r.wt,r.mutant,r.delta].every(Number.isFinite) || typeof r.atom_name !== 'string'
          || typeof r.chain !== 'string' || typeof r.insertion !== 'string' || !Number.isInteger(r.number)) {
        throw Error('The server returned an incomplete atom contribution.');
      }
      return {...r,key:String(key),inputAtom:uploadAtom(r)};
    }).sort((a,b) => Math.abs(b.delta) - Math.abs(a.delta));
    report = {...data,rows,target:submittedTarget};
    const ranked = data.alternatives;
    const expected = Array.from(alphabet).filter(aa => aa !== submittedTarget.residue.aa);
    if (Array.isArray(ranked) && ranked.length === expected.length
        && ranked.every(r => expected.includes(r.mutant) && Number.isFinite(r.score))
        && new Set(ranked.map(r => r.mutant)).size === expected.length) {
      alternatives = ranked.slice().sort((a,b) => b.score-a.score);
      refreshMutants(submittedTarget.mutant);
    }
    const allele = alternatives?.find(r => r.mutant === submittedTarget.mutant);
    $('atomRank').hidden = !allele;
    $('atomRank').textContent = allele
      ? 'Rank '+(1+alternatives.filter(r => r.score > allele.score).length)+'/'+alternatives.length+' at this site' : '';
    $('atomVariant').textContent = residueLabel(submittedTarget.residue) + ' → ' + submittedTarget.mutant;
    $('atomTotal').textContent = signed(data.score);
    $('atomSubtotal').textContent = signed(data.atom_sum);
    $('atomPairs').textContent = signed(data.pair_sum);
    $('atomPairMetric').hidden = !data.pair_sum;
    $('atomFind').value = '';
    $('atomSign').value = 'all';
    $('atomOutput').hidden = false;
    $('atomActive').hidden = true;
    renderTable();
    status(rows.length ? '' : 'No opposite-partner heavy atoms in model support.');
    if (rows.length) showRow(rows.find(r => r.inputAtom) || rows[0]); else styleViewer();
  }

  async function run(event) {
    event.preventDefault();
    if (request || !context || state.busy || state.explaining) return;
    const residue = eligible().find(r => r.id === targetSelect.value);
    const mutant = mutantSelect.value;
    if (!residue || !alphabet.includes(mutant) || mutant === residue.aa) return;
    resetOutput();
    const current = request = {residue,mutant};
    const payload = {structure_id:state.structure.id,...chains(),residue_id:residue.id,mutant};
    status('Scoring the variant and reading heavy-atom contributions…');
    controls();
    styleViewer();
    try {
      let reply = await api('/api/atom-explanations', payload);
      while (request === current && !['completed','failed'].includes(reply.status)) {
        await new Promise(resolve => setTimeout(resolve,700));
        if (request !== current) return;
        reply = await api('/api/atom-explanations/'+encodeURIComponent(reply.id));
      }
      if (request !== current) return;
      if (reply.status === 'failed') throw Error(reply.error || 'Atom-level scoring failed.');
      applyResult(reply.result,current);
    } catch (error) {
      if (request === current) status(error.message,true);
    } finally {
      if (request === current) {
        request = null;
        updateControls();
      }
    }
  }

  function targetAnchor() {
    return state.structure?.atoms.find(a => a.residue_id === targetSelect.value && a.atom === 'CA');
  }

  function paint() {
    clearDrawing();
    const viewer = state.viewer;
    const active = !panel.hidden && context === structureContext();
    $('atomViewerKey').hidden = !active;
    if (!active || !viewer) return;
    document.querySelector('.viewer-legend').hidden = true;
    const anchor = targetAnchor();
    if (!anchor) return;
    const serial = anchor.serial;
    const position = point(anchor);
    const residue = state.structure.residues.find(r => r.id === anchor.residue_id);
    const rep = $('representation').value;
    const [a,b] = [$('leftChain').value,$('rightChain').value];
    const ribbon = color => rep === 'line' ? {line:{color}}
      : rep === 'stick' ? {stick:{color,radius:.12}} : {cartoon:{color,opacity:.88}};
    viewer.setStyle({},ribbon('#e1e8e9'));
    viewer.setStyle({chain:a},ribbon('#b7d3db'));
    viewer.setStyle({chain:b},ribbon('#e3c6d0'));
    viewer.setStyle({resn:['HOH','WAT']},{});
    const backbone = state.structure.atoms.filter(x => x.residue_id === anchor.residue_id
      && ['N','CA','C','O'].includes(x.atom)).map(x => x.serial);
    viewer.addStyle({serial:backbone},{stick:{radius:.22,color:colors.target}});
    viewer.addStyle({serial},{sphere:{scale:.45,color:colors.target}});
    const labelStyle = {font:'Arial',fontSize:17,backgroundColor:'#ffffff',backgroundOpacity:.95,borderThickness:0,inFront:true};
    labels.push(viewer.addLabel(residueLabel(residue)+(report?' → '+report.target.mutant:''),{
      ...labelStyle,position,fontColor:'#896522'
    }));
    if (!report) return;
    for (const row of report.rows.filter(r => r.inputAtom && r.delta !== 0).slice(0,12)) {
      viewer.addStyle({serial:row.inputAtom.serial},{sphere:{scale:.29,color:colors[sign(row.delta)]}});
    }
    if (!activeRow?.inputAtom) return;
    const activeAtom = activeRow.inputAtom;
    const color = colors[sign(activeRow.delta)];
    const end = point(activeAtom);
    viewer.addStyle({serial:activeAtom.serial},{sphere:{scale:.49,color}});
    labels.push(viewer.addLabel(atomLabel(activeRow),{...labelStyle,position:end,fontColor:color}));
    const distance = Math.hypot(end.x-position.x,end.y-position.y,end.z-position.z);
    if (!distance) return;
    const segments = Math.min(13,Math.max(3,Math.ceil(distance/.9)));
    const interpolate = t => ({x:position.x+(end.x-position.x)*t,y:position.y+(end.y-position.y)*t,z:position.z+(end.z-position.z)*t});
    for (let i=0;i<segments;i++) {
      shapes.push(viewer.addCylinder({start:interpolate(i/segments),end:interpolate((i+.6)/segments),
        color,radius:.07,fromCap:1,toCap:1}));
    }
  }

  function viewerClick(atom) {
    if (panel.hidden || !report) return false;
    const row = report.rows.find(r => r.inputAtom?.serial === atom.serial);
    if (!row) return false;
    showRow(row,false);
    return true;
  }

  function download(format) {
    if (!report) return;
    const {rows:ranked,target,...totals} = report;
    const rows = ranked.map(({key,inputAtom,...atom}) => atom);
    const contextFields = {
      model:totals.model, model_id:totals.model_id, checkpoint_sha256:totals.checkpoint_sha256,
      structure_sha256:totals.structure_sha256, left:JSON.stringify(totals.left), right:JSON.stringify(totals.right),
      readout:totals.readout, target_chain:target.residue.chain,
      target_number:target.residue.number, target_insertion:target.residue.icode,
      target_wt:target.residue.aa, target_mutant:target.mutant,
    };
    const fields = [...Object.keys(contextFields),'chain','number','insertion','residue','atom_name','serial','wt','mutant','delta'];
    const escape = value => '"' + String(value ?? '').replaceAll('"','""') + '"';
    const body = format === 'json' ? JSON.stringify({...totals,target,rows},null,2)
      : [fields.join(','),...rows.map(row => fields.map(key => escape(row[key] ?? contextFields[key])).join(','))].join('\r\n');
    const url = URL.createObjectURL(new Blob([body],{type:format === 'json' ? 'application/json' : 'text/csv;charset=utf-8'}));
    const link = node('a');
    link.href = url;
    link.download = 'necto-interface-atoms.'+format;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url),2000);
  }

  $('atomOpen').onclick = open;
  $('atomClose').onclick = () => {
    close();
    $('atomOpen').focus();
  };
  $('atomForm').onsubmit = run;
  targetSelect.onchange = () => {
    alternatives = null;
    refreshMutants(mutantSelect.value);
    resetOutput();
    controls();
    styleViewer();
  };
  mutantSelect.onchange = () => {
    resetOutput();
    controls();
    styleViewer();
  };
  $('atomFind').oninput = renderTable;
  $('atomSign').onchange = renderTable;
  $('atomCsv').onclick = () => download('csv');
  $('atomJson').onclick = () => download('json');
  sync();
  return {sync,close,paint,viewerClick};
})();
