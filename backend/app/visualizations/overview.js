// Dashboard indices refer to the API order, before the explorer adds its heatmap.
let source;
const selected = new Map();
const formatNumber = n => n.toLocaleString('en-US');
function node(parent, tag, text, cls){
  const item=document.createElement(tag);
  if(text!==undefined)item.textContent=text;
  if(cls)item.className=cls;
  parent.append(item);
  return item;
}
function startOverview(data,filtering,detail){
  const prior=new Map();
  if(filtering)for(const [kind,i] of selected)prior.set(kind,JSON.stringify(source.recommendations[i].columns));
  source=data;
  selected.clear();
  for(const [kind,ids] of Object.entries(data.dashboard.groups)){
    const match=ids.find(i=>JSON.stringify(data.recommendations[i].columns)===prior.get(kind));
    selected.set(kind,match??ids[0]);
  }
  el('switcher').hidden=false;
  el('chartsTab').disabled=!data.recommendations.length;
  el('chartsTab').onclick=()=>showPage(false);
  el('overviewTab').onclick=()=>showPage(true);
  const metrics=el('metrics');
  metrics.replaceChildren();
  const pct=data.dashboard.completeness;
  const complete=pct<100&&pct>=99.995?'>99.99%':pct.toFixed(2)+'%';
  for(const [label,value] of [['Rows',formatNumber(data.rows)],['Missing cells',formatNumber(data.missing)],
    ['Cells filled',complete],['Duplicate rows',formatNumber(data.dashboard.duplicate_rows)]]){
    const metric=node(metrics,'div');
    node(metric,'small',label);
    node(metric,'b',value);
  }
  const stayOnML=filtering&&!el('ml').hidden;
  setupTargets(data,filtering);
  el('mlTab').onclick=showTargets;
  const stayOnAsk=filtering&&!el('askData').hidden;
  setupQuestions(data,filtering);
  if(stayOnAsk)showQuestions();
  else if(stayOnML)showTargets();
  else showPage(!detail);
}
function showPage(overview){
  el('askData').hidden=true;
  el('askTab').setAttribute('aria-pressed','false');
  el('ml').hidden=true;
  el('mlTab').setAttribute('aria-pressed','false');
  el('downloadPDF').hidden=false;
  el('skipped').hidden=false;
  el('overview').hidden=!overview;
  el('layout').hidden=overview;
  el('overviewTab').setAttribute('aria-pressed',String(overview));
  el('chartsTab').setAttribute('aria-pressed',String(!overview));
  document.querySelector('h1').textContent=overview?'Dataset overview':'Chart explorer';
  if(overview)paintOverview();
  else{
    draw(current);
    const list=el('choices'), button=list.children[current];
    list.scrollTop+=button.getBoundingClientRect().top-list.getBoundingClientRect().top;
    el('switcher').scrollIntoView({block:'start'});
  }
}
function paintOverview(){
  const panels=el('panels');
  panels.querySelectorAll('.js-plotly-plot').forEach(p=>Plotly.purge(p));
  panels.replaceChildren();
  // Let the grid settle before Plotly measures any card.
  const updates=[];
  const titles={bar:'Category breakdown',histogram:'Distribution',scatter:'Relationship',missing_values:'Missing values'};
  for(const [kind,indices] of Object.entries(source.dashboard.groups)){
    const card=node(panels,'article'), head=node(card,'header');
    node(head,'h2',titles[kind]);
    if(kind!=='missing_values'){
      const menu=node(head,'select');
      menu.setAttribute('aria-label',titles[kind]);
      for(const i of indices){
        const label=source.recommendations[i].columns.map(displayName).join(' × ');
        node(menu,'option',label).value=i;
      }
      menu.value=selected.get(kind);
      menu.onchange=()=>{
        selected.set(kind,Number(menu.value));
        update();
      };
    }
    const caption=node(card,'small'), plot=node(card,'div'), text=node(card,'p');
    const open=node(card,'button','Explore chart →');
    open.onclick=()=>{
      current=report.recommendations.indexOf(source.recommendations[selected.get(kind)]);
      showPage(false);
    };
    function update(){
      const spec=source.recommendations[selected.get(kind)];
      text.textContent=spec.insight;
      if(kind==='bar'||kind==='missing_values')rankBars(spec,plot,caption);
      else miniChart(spec,plot,caption);
    }
    updates.push(update);
  }
  for(const update of updates)update();
}
function rankBars(spec,plot,caption){
  const quality=spec.chart==='missing_values';
  const rows=spec.x.map((name,i)=>[quality?displayName(name):name,spec.y[i]]).sort((a,b)=>b[1]-a[1]);
  plot.replaceChildren();
  plot.className=quality?'ranks quality':'ranks';
  caption.textContent=(quality?formatNumber(source.missing)+' missing cells':formatNumber(spec.valid)+' valid rows')+
    (rows.length>5?' · Top 5 of '+rows.length:'');
  for(const [name,n] of rows.slice(0,5)){
    const row=node(plot,'div'), label=node(row,'div',undefined,'rank');
    node(label,'span',name);
    node(label,'b',formatNumber(n));
    const track=node(row,'div',undefined,'track');
    node(track,'div').style.width=(100*n/rows[0][1])+'%';
  }
}
const boxExplanation='Each box shows the middle 50%. The line marks the median and whiskers show the full range.';
function renderGroups(plot,{key,measure,groups},layout,color,detail){
  const values=k=>groups.map(g=>g[k]);
  const ticks=groups.map(g=>safe(g.level)+'<br>n='+formatNumber(g.count));
  Object.assign(layout.xaxis,{type:'category',title:{text:safe(displayName(key))},
    tickmode:'linear',dtick:1});
  layout.yaxis.title={text:safe(displayName(measure))};
  layout.showlegend=false;
  const trace={type:'box',orientation:'v',x:ticks,q1:values('q1'),median:values('median'),
    q3:values('q3'),lowerfence:values('minimum'),upperfence:values('maximum'),boxpoints:false,
    line:{color:color('green'),width:2},name:safe(displayName(measure))};
  return Plotly.react(plot,[trace],layout,{responsive:true,displaylogo:false,displayModeBar:detail?'hover':false});
}
function miniChart(spec,plot,caption){
  const scatter=spec.chart==='scatter';
  const css=getComputedStyle(document.body), color=k=>css.getPropertyValue('--'+k).trim();
  plot.className='mini';
  caption.textContent=formatNumber(spec.valid)+(scatter?' complete pairs':' valid rows');
  const axis={automargin:true,gridcolor:color('edge'),zeroline:false};
  const layout={height:212,margin:{l:38,r:14,t:10,b:32},showlegend:false,
    font:{color:color('soft'),size:11},paper_bgcolor:color('card'),plot_bgcolor:color('card'),
    xaxis:{...axis,showgrid:false},yaxis:{...axis}};
  let trace;
  if(scatter){
    if(spec.grouped){
      caption.textContent+=' · Grouped boxes · Whiskers show the full range';
      return renderGroups(plot,spec.grouped,layout,color,false);
    }
    if(spec.valid>spec.x.length)caption.textContent+=' · '+formatNumber(spec.x.length)+' shown';
    if(spec.pearson!=null)caption.textContent+=' · Pearson '+spec.pearson.toFixed(3);
    layout.xaxis.title={text:safe(displayName(spec.columns[0]))};
    layout.yaxis.title={text:safe(displayName(spec.columns[1]))};
    const dense=spec.x.length>200;
    trace={type:'scatter',mode:'markers',x:spec.x,y:spec.y,
      marker:{size:dense?5:9,opacity:dense ? .42 : .9,color:color('green')}};
  }else{
    const edges=spec.edges;
    trace={type:'bar',x:spec.y.map((_,i)=>edges[i]/2+edges[i+1]/2),y:spec.y,
      width:spec.y.map((_,i)=>(edges[i+1]-edges[i])*.97),marker:{color:color('orange')},
      customdata:spec.y.map((_,i)=>'['+edges[i]+', '+edges[i+1]+(i===spec.y.length-1?']':')')),
      hovertemplate:'%{customdata}<br>%{y} rows<extra></extra>'};
    if(Math.max(...spec.y)<=10)layout.yaxis.dtick=1;
  }
  Plotly.react(plot,[trace],layout,{responsive:true,displayModeBar:false});
}

// Keep the original File in this tab only. Each request starts from all rows.
let originalFile, unfiltered;
let activeFilters=new Map();
function setupFilters(data){
  const container=el('filters');
  container.replaceChildren();
  container.hidden=!data.filter_options.length;
  for(const field of data.filter_options){
    const label=node(container,'label',displayName(field.name));
    const select=node(label,'select');
    select.dataset.column=field.column;
    select.setAttribute('aria-label','Filter '+displayName(field.name));
    node(select,'option','All values').value='';
    field.values.forEach((name,i)=>node(select,'option',name==='All values'||name==='(Missing)'?'"'+name+'"':name).value=i);
    if(field.missing)node(select,'option','(Missing)').value=-1;
    select.onchange=()=>{
      const next=new Map(activeFilters);
      if(select.value==='')next.delete(field.column);
      else next.set(field.column,Number(select.value));
      requestData(originalFile,next);
    };
  }
  node(container,'output').id='scope';
  const reset=node(container,'button','Reset filters');
  reset.id='resetFilters';
  reset.onclick=()=>requestData(originalFile,new Map());
}
async function requestData(file,next){
  const controls=()=>document.querySelectorAll('#upload,#downloadPDF,#filters select,#resetFilters');
  controls().forEach(item=>item.disabled=true);
  el('status').textContent=next?'Updating charts…':'Reading dataset…';
  try{
    let data=unfiltered;
    if(!next||next.size){
      const form=new FormData();
      form.append('file',file);
      if(next)form.append('filters',JSON.stringify([...next]));
      const response=await fetch(el('file').dataset.endpoint,{method:'POST',body:form});
      data=await response.json();
      if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'Check your file.');
    }
    if(!next){
      originalFile=file;
      unfiltered=data;
      setupFilters(data);
    }
    activeFilters=next||new Map();
    render(data,Boolean(next));
    el('scope').textContent=formatNumber(data.rows)+' of '+formatNumber(data.total_rows)+' rows';
  }catch(error){
    el('status').textContent=error.message;
  }finally{
    controls().forEach(item=>item.disabled=false);
    for(const field of document.querySelectorAll('#filters select')){
      field.value=activeFilters.get(Number(field.dataset.column))??'';
    }
    if(el('resetFilters'))el('resetFilters').disabled=!activeFilters.size;
  }
}

// Export the current dashboard snapshot, including its active filters.
document.getElementById('downloadPDF').onclick=async function(){
  const form=new FormData();
  form.append('file',originalFile);
  form.append('filters',JSON.stringify([...activeFilters]));
  const snapshot=Object.fromEntries(selected);
  if(!el('layout').hidden){
    // The explorer prepends a heatmap, so resolve the original API index by identity.
    const active=report.recommendations[current];
    const index=source.recommendations.indexOf(active);
    if(index>=0)snapshot[active.chart]=index;
  }
  form.append('selection',JSON.stringify(snapshot));
  const controls=[this,...document.querySelectorAll('#upload,#filters select,#resetFilters')];
  const enabled=controls.filter(c=>!c.disabled);
  enabled.forEach(c=>c.disabled=true);
  this.textContent='Preparing PDF…';
  try{
    const response=await fetch('/visualizations/report',{method:'POST',body:form});
    if(!response.ok||!response.headers.get('content-type')?.includes('application/pdf'))
      throw Error('Export failed. Check that ReportLab is installed and try again.');
    const url=URL.createObjectURL(await response.blob());
    const link=document.createElement('a');
    link.href=url;
    link.download='DataPilot-report.pdf';
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),60000);
    el('status').textContent='PDF ready.';
  }catch(error){el('status').textContent=error.message;}
  finally{
    this.textContent='Download PDF';
    enabled.forEach(c=>c.disabled=false);
  }
};


function showTargets(){
  el('askData').hidden=true;
  el('askTab').setAttribute('aria-pressed','false');
  for(const id of ['overview','layout','downloadPDF','skipped'])el(id).hidden=true;
  for(const id of ['overviewTab','chartsTab'])el(id).setAttribute('aria-pressed','false');
  el('ml').hidden=false;
  redrawEvaluation();
  el('mlTab').setAttribute('aria-pressed','true');
  document.querySelector('h1').textContent='Machine learning';
}

function setupTargets(data,filtering){
  const target=el('target'), task=el('task'), output=el('prediction');
  const prior=filtering?target.value:'', previousTask=filtering?task.value:'';
  const omitted=el('omitted').querySelector('ul');
  omitted.replaceChildren();
  target.replaceChildren(new Option('Choose a column',''));
  data.targets.forEach((item,i)=>{
    if(item.tasks.length)target.add(new Option(item.name,String(i)));
    else node(omitted,'li',item.name+' — '+item.reason);
  });
  el('omitted').hidden=!omitted.children.length;
  target.disabled=target.options.length===1;
  if(prior && data.targets[prior]?.tasks.length)target.value=prior;
  function describe(){
    output.replaceChildren();
    resetPreview();
    const item=data.targets[target.value];
    if(!item){
      node(output,'p',target.disabled?'No eligible targets. Try resetting filters or uploading another dataset.':
        'Select a column to see the suggested task and available rows.');
      return;
    }
    const classification=task.value==='classification';
    const title=classification?(item.distinct===2?'Binary classification':'Multiclass classification'):'Regression';
    node(output,'b',title+' · '+(classification?'Predict a category':'Predict a number'));
    node(output,'p',item.reason);
    node(output,'p',formatNumber(item.valid)+' of '+formatNumber(data.rows)+' rows have usable target values · '+
      formatNumber(item.distinct)+' distinct values · '+formatNumber(item.excluded)+' excluded');
    if(classification)node(output,'p','Smallest class has '+count(item.smallest,'row')+
      (item.smallest<5?'. Some classes may be too small for reliable evaluation.':'.'));
    if(item.valid<30)node(output,'p','Small sample. Model evaluation may be unreliable.');
    if(!data.targets.some(other=>other!==item && other.tasks.length))
      node(output,'p','No other eligible columns are available as predictors.');
  }
  function refresh(preferred){
    const item=data.targets[target.value];
    task.replaceChildren();
    for(const kind of item?.tasks||[]){
      const label=kind==='regression'?'Regression':'Classification';
      task.add(new Option(label+(kind===item.tasks[0]?' (suggested)':''),kind));
    }
    if(item?.tasks.includes(preferred))task.value=preferred;
    task.disabled=task.options.length<2;
    describe();
  }
  target.onchange=()=>refresh('');
  task.onchange=describe;
  refresh(previousTask);
}


let previewController, reportPrep, reportController;
const reportImportance=new WeakMap();
let omittedInputs=new Set();
function testKey(task){
  const filters=JSON.stringify([...activeFilters].sort((a,b)=>a[0]-b[0]));
  return JSON.stringify([el('target').value,task,filters]);
}
function savedTest(){
  return finalTests.get(originalFile)?.get(testKey(el('task').value));
}
function showPicker(result){
  const root=el('featurePicker');
  root.replaceChildren();
  root.hidden=false;
  const group=node(root,'fieldset');
  node(group,'legend','Choose predictors');
  node(group,'small','Keep only inputs available when making a prediction. Changing the target, task or filters resets your choices.');
  const grid=node(group,'div',undefined,'taskFields');
  const all=node(group,'button','Select all');
  all.type='button';
  const status=node(group,'span');
  status.setAttribute('role','status');
  const eligible=new Set([...result.numeric,...result.categorical,...result.manual_exclusions]);
  const boxes=[];
  source.targets.forEach(({name},index)=>{
    if(!eligible.has(name))return;
    const label=node(grid,'label');
    const box=node(label,'input');
    box.type='checkbox';
    box.checked=!omittedInputs.has(index);
    node(label,'span',name);
    boxes.push(box);
    box.onchange=()=>{
      if(box.checked)omittedInputs.delete(index);
      else omittedInputs.add(index);
      update(true);
    };
  });
  all.onclick=()=>{
    omittedInputs.clear();
    boxes.forEach(box=>box.checked=true);
    update(true);
  };
  function update(changed){
    const n=boxes.length-omittedInputs.size;
    all.disabled=!omittedInputs.size;
    status.textContent=n+' of '+boxes.length+' selected';
    if(!changed)return;
    previewController?.abort();
    resetTraining();
    el('prepared').replaceChildren();
    el('prepare').disabled=!n;
    el('prepare').textContent='Update preview';
    status.textContent+=n?' · Update the preview before training.':' · Keep at least one predictor.';
  }
  update(false);
  if(savedTest())lockPicker();
}
function lockPicker(){
  const root=el('featurePicker');
  root.querySelector('fieldset').disabled=true;
  root.querySelector('[role=status]').textContent='Predictors locked because the final test has been used for this selection.';
}
function resetPreview(){
  omittedInputs=new Set(savedTest()?.excludedInputs||[]);
  el('featurePicker').hidden=true;
  el('featurePicker').replaceChildren();
  resetTraining();
  previewController?.abort();
  el('prepared').replaceChildren();
  el('prepare').disabled=el('target').value==='';
  el('prepare').textContent='Preview preprocessing';
}
document.getElementById('prepare').onclick=async function(){
  resetTraining();
  const controller=new AbortController();
  previewController=controller;
  const panel=el('prepared'), form=new FormData();
  form.append('file',originalFile);
  form.append('filters',JSON.stringify([...activeFilters]));
  form.append('target',el('target').value);
  form.append('excluded',JSON.stringify([...omittedInputs]));
  form.append('task',el('task').value);
  this.disabled=true;
  this.textContent='Preparing…';
  panel.replaceChildren();
  try{
    const response=await fetch('/ml/preprocess',{method:'POST',body:form,signal:controller.signal});
    const result=await response.json();
    if(controller.signal.aborted)return;
    if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Check the target and filters.');
    showPicker(result);
    reportPrep=result;
    el('training').hidden=false;
    node(panel,'h2','Preprocessing preview · '+displayName(result.target));
    const cards=node(panel,'div',undefined,'prepCounts');
    for(const [label,value] of [['Training rows',result.training_rows],['Test rows',result.test_rows],
        ['Target rows excluded',result.excluded_rows],['Output features',result.output_features]]){
      const card=node(cards,'div');
      node(card,'small',label);
      node(card,'b',formatNumber(value));
    }
    function line(title,text){
      const row=node(panel,'p');
      node(row,'b',title+' · ');
      row.append(text);
    }
    line('Split',result.task==='classification'?'Stratified by class':'Random holdout');
    if(result.numeric.length)line('Median fill and standard scaling',result.numeric.join(', '));
    if(result.categorical.length)line('Most frequent fill and one-hot encoding',result.categorical.join(', '));
    line('Missing predictor cells filled',formatNumber(result.training_imputed)+' in training, '+
      formatNumber(result.test_imputed)+' in testing');
    if(result.unseen)line('Unseen test categories',result.unseen+' entries encoded as all zeros for their column.');
    if(result.manual_exclusions.length)line('Excluded by you',result.manual_exclusions.join(', '));
    if(result.skipped.length)line('Skipped predictors',result.skipped.map(s=>s.column+' ('+s.reason+')').join(', '));
    node(panel,'p','Only training rows determine the transformations. Review predictors for information that would be unavailable at prediction time. This preview is temporary.');
    showQuality(panel,result.quality,result.task);
  }catch(error){
    if(!controller.signal.aborted)panel.textContent=error.message;
  }finally{
    if(!controller.signal.aborted){
      this.disabled=false;
      this.textContent='Preview preprocessing';
    }
  }
};

let trainingController;
function resetTraining(){
  reportPrep=undefined;
  trainingController?.abort();
  clearEvaluation();
  el('training').hidden=true;
  el('results').replaceChildren();
  el('train').disabled=false;
  el('train').textContent='Train models';
}

function renderComparison(panel,data){
  const classification=data.task==='classification';
  const primary=classification?'accuracy':'mean absolute error';
  const format=v=>classification?(100*v).toFixed(2)+'%':v.toLocaleString('en-US',{maximumSignificantDigits:5});
  const rows=data.models;
  const baseline=rows[0].metrics[0];
  const best=rows.slice(1).reduce((a,b)=>
    (classification?b.metrics[0]>a.metrics[0]:b.metrics[0]<a.metrics[0])?b:a);
  const gain=(best.metrics[0]-baseline)*(classification?1:-1);
  panel.replaceChildren();
  node(panel,'h2','Validation results · '+displayName(data.target));
  const counts=node(panel,'div',undefined,'prepCounts');
  for(const [label,n] of [['Fitting rows',data.fit_rows],['Validation rows',data.validation_rows],
      ['Reserved test rows',data.reserved_rows],['Input features',data.features]]){
    const card=node(counts,'div');
    node(card,'small',label);
    node(card,'b',formatNumber(n));
  }
  node(panel,'p',classification?'Higher is better. Accuracy counts correct predictions. Macro F1 gives each class equal weight.':
    'Lower is better. MAE is the average absolute error. RMSE gives larger errors more weight.');
  const table=node(panel,'table');
  table.setAttribute('aria-label','Validation scores');
  const head=node(node(table,'thead'),'tr');
  for(const label of classification?['Model','Accuracy','Macro F1']:['Model','MAE','RMSE'])
    node(head,'th',label).scope='col';
  const body=node(table,'tbody');
  for(const model of rows){
    const row=node(body,'tr');
    node(row,'th',model.name).scope='row';
    for(const score of model.metrics)node(row,'td',format(score));
    if(model===best && gain>0)row.className='lead';
  }
  let message='No model improved on the baseline for '+primary+' on this split.';
  if(gain>0){
    const amount=classification?(100*gain).toFixed(2)+' percentage points':(100*gain/baseline).toFixed(2)+'%';
    message=best.name+(classification?' raised accuracy by ':' reduced mean absolute error by ')+amount+' compared with the baseline on this split.';
  }
  node(panel,'p',message+' Results can vary across splits.','comparison');
  node(panel,'small',classification?'The baseline always predicts the most frequent training class.':
    'The baseline always predicts the median target value from the fitting rows.');
  buildTuning(panel,data,best,gain>0?best:rows[0],classification,format);
}

document.getElementById('train').onclick=async function(){
  const controller=new AbortController();
  trainingController=controller;
  const form=new FormData(), panel=el('results');
  form.append('file',originalFile);
  form.append('filters',JSON.stringify([...activeFilters]));
  form.append('target',el('target').value);
  form.append('excluded',JSON.stringify([...omittedInputs]));
  form.append('task',el('task').value);
  this.disabled=true;
  el('prepare').disabled=true;
  this.textContent='Training…';
  clearEvaluation();
  panel.textContent='Fitting four models and a baseline…';
  try{
    const response=await fetch('/ml/train',{method:'POST',body:form,signal:controller.signal});
    const result=await response.json();
    if(controller.signal.aborted)return;
    if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Check the selected target.');
    renderComparison(panel,result);
  }catch(error){
    if(!controller.signal.aborted)panel.textContent=error.message;
  }finally{
    if(!controller.signal.aborted){
      this.disabled=false;
      this.textContent='Train again';
      el('prepare').disabled=false;
    }
  }
};

let redrawEvaluation=()=>{};
function clearEvaluation(){
  updateModelQuestions(undefined);
  tuningController?.abort();
  stabilityController?.abort();
  reportController?.abort();
  batchController?.abort();
  scenarioController?.abort();
  finalController?.abort();
  importanceController?.abort();
  const plot=document.querySelector('#evaluation .diagnostic');
  if(plot)Plotly.purge(plot);
  redrawEvaluation=()=>{};
}

function buildEvaluation(panel,data,best,classification,format){
  const root=node(panel,'div');
  root.id='evaluation';
  const metric=classification?'accuracy':'MAE';
  node(root,'h2','Validation '+metric+' by model');
  const maximum=classification?1:Math.max(...data.models.map(m=>m.metrics[0]))||1;
  data.models.forEach((model,i)=>{
    const row=node(root,'div',undefined,'evalBar');
    node(row,'span',model.name);
    const track=node(row,'div',undefined,i?'track':'track baseline');
    node(track,'div').style.width=(100*model.metrics[0]/maximum)+'%';
    node(row,'span',format(model.metrics[0]));
  });
  const controls=node(root,'div',undefined,'controls');
  const model=node(node(controls,'label','Inspect model'),'select');
  model.id='inspectModel';
  data.models.forEach((row,i)=>model.add(new Option(row.name,i)));
  model.value=String(data.models.indexOf(best));
  const view=node(node(controls,'label','Validation chart'),'select');
  view.id='evalView';
  if(classification)view.add(new Option('Confusion matrix','matrix'));
  else{
    view.add(new Option('Actual vs predicted','actual'));
    view.add(new Option('Residuals','residual'));
  }
  const summary=node(root,'div'), plot=node(root,'div',undefined,'diagnostic');
  const notes=node(root,'div');
  const updateImportance=importancePanel(root,data);
  redrawEvaluation=()=>{
    if(el('ml').hidden)return;
    summary.replaceChildren();
    notes.replaceChildren();
    const selected=data.models[Number(model.value)], d=selected.detail;
    updateImportance(Number(model.value));
    const validation=selected.metrics[0];
    node(summary,'b','Fitting '+metric+' '+format(d.fit)+' · Validation '+metric+' '+format(validation));
    const rule=classification?'accuracy drops by at least 10 percentage points':'MAE rises by more than 25%';
    if(d.large_gap)node(summary,'p','Possible overfitting. Validation performance is worse than fitting performance.','warning');
    node(summary,'p','A warning appears when '+rule+' from fitting to validation. This is a screening rule.','');
    const style=getComputedStyle(document.body), color=k=>style.getPropertyValue('--'+k).trim();
    const axis={gridcolor:color('edge'),zeroline:false,automargin:true};
    const layout={paper_bgcolor:color('card'),plot_bgcolor:color('card'),font:{color:color('ink')},
      showlegend:false,margin:{l:50,r:18,t:18,b:48},xaxis:{...axis},yaxis:{...axis}};
    let traces;
    if(classification){
      const ids=d.labels.map((_,i)=>i);
      const ticks={tickmode:'array',tickvals:ids,ticktext:d.labels.map((v,i)=>d.labels.length>6||v.length>16?String(i+1):safe(v))};
      Object.assign(layout.xaxis,ticks,{title:{text:'Predicted class'}});
      Object.assign(layout.yaxis,ticks,{title:{text:'Actual class'},autorange:'reversed'});
      plot.style.height=Math.max(300,d.labels.length*30)+'px';
      traces=[{type:'heatmap',z:d.matrix,x:ids,y:ids,zmin:0,showscale:false,
        colorscale:[[0,'#f6edd7'],[1,'#62c6a7']],xgap:2,ygap:2,
        texttemplate:d.labels.length>9?'':'%{z}',textfont:{color:'#10241c'},
        hovertemplate:'Actual %{customdata[0]}<br>Predicted %{customdata[1]}<br>%{z} rows<extra></extra>',
        customdata:d.labels.map(a=>d.labels.map(b=>[safe(a),safe(b)]))}];
      const hits=d.matrix.reduce((sum,row,i)=>sum+row[i],0);
      node(notes,'p',formatNumber(hits)+' of '+formatNumber(data.validation_rows)+' predictions were correct. The diagonal counts correct predictions.');
      const table=node(node(notes,'div',undefined,'evalScroll'),'table');
      const header=node(node(table,'thead'),'tr');
      for(const title of ['Class','Precision','Recall','F1','Rows'])node(header,'th',title).scope='col';
      const body=node(table,'tbody');
      d.labels.forEach((label,i)=>{
        const row=node(body,'tr');
        node(row,'th',(i+1)+'. '+label).scope='row';
        for(const values of [d.precision,d.recall,d.f1])node(row,'td',format(values[i]));
        node(row,'td',formatNumber(d.support[i]));
      });
      node(notes,'small','Precision measures how often a predicted label was correct. Recall measures how many actual cases were found. An unpredicted class receives zero precision.');
    }else{
      const residual=view.value==='residual';
      const x=residual?d.predicted:d.actual;
      const y=residual?d.actual.map((v,i)=>v-d.predicted[i]):d.predicted;
      const extent=residual?x:x.concat(y);
      const low=Math.min(...extent), high=Math.max(...extent);
      const domain=low===high?[low-1,high+1]:[low,high];
      layout.xaxis.title={text:residual?'Predicted':'Actual'};
      layout.yaxis.title={text:residual?'Actual − predicted':'Predicted'};
      traces=[{type:'scatter',x:domain,y:residual?[0,0]:domain,mode:'lines',hoverinfo:'skip',
        line:{dash:'dash',color:color('orange')}},
        {type:'scatter',mode:'markers',x,y,marker:{color:color('green'),opacity:.6,size:7},
         hovertemplate:(residual?'Predicted %{x}<br>Residual':'Actual %{x}<br>Predicted')+' %{y}<extra></extra>'}];
      node(notes,'p',residual?'Points above zero are underpredictions. Points below zero are overpredictions.':
        'The dashed line marks perfect predictions. Points farther away have larger errors.');
      node(notes,'p',d.r2===null?'R² is undefined for these validation values.':
        'Validation R² = '+d.r2.toFixed(3)+'. '+(d.r2<0?'Squared error exceeds that of predicting the validation mean.':'A value of 1 means a perfect fit. Zero matches the squared error of predicting the validation mean.'));
      node(notes,'small',formatNumber(x.length)+' points shown. Metrics use all '+formatNumber(data.validation_rows)+' validation rows.');
    }
    Plotly.react(plot,traces,layout,{responsive:true,displaylogo:false,displayModeBar:false});
  };
  model.onchange=view.onchange=redrawEvaluation;
  redrawEvaluation();
}

// Keep scores and a temporary prediction handle for this upload. Changing views must not reopen model selection.
const finalTests=new WeakMap();
let finalController;
function buildFinalTest(panel,data,suggestion,classification,format){
  const file=originalFile, target=el('target').value;
  const filters=JSON.stringify([...activeFilters].sort((a,b)=>a[0]-b[0]));
  const key=testKey(data.task);
  if(!finalTests.has(file))finalTests.set(file,new Map());
  const history=finalTests.get(file);
  const root=node(panel,'section');
  root.id='finalTest';
  node(root,'h2','Final test · '+displayName(data.target));
  const saved=history.get(key);
  if(saved){show(saved);return;}
  node(root,'p','Choose once using validation results. DataPilot will refit preprocessing and the selected model on all '+
    formatNumber(data.fit_rows+data.validation_rows)+' training rows, then score '+formatNumber(data.reserved_rows)+' reserved rows.');
  node(root,'p','Original single-split suggestion by validation '+(classification?'accuracy':'MAE')+' · '+suggestion.name+
    '. Run cross-validation for a five-fold recommendation. You can choose any available model.');
  const controls=node(root,'div',undefined,'controls');
  const chooser=node(node(controls,'label','Final model'),'select');
  chooser.id='finalModel';
  for(const row of data.models)chooser.add(new Option(row.name,row.name));
  chooser.value=suggestion.name;
  const button=node(controls,'button','Evaluate on test data');
  let estimate;
  if(!classification){
    const label=node(root,'label',undefined,'intervalChoice');
    estimate=node(label,'input');
    estimate.type='checkbox';
    estimate.checked=true;
    node(label,'span','Estimate prediction intervals for What if? Adds five training fits for a non-baseline model.');
  }
  node(root,'small','Use the test set only once. Choosing another model after seeing test scores makes the estimate less reliable.');
  const status=node(root,'p');
  button.onclick=async()=>{
    const controller=new AbortController();
    finalController=controller;
    const group=el('featurePicker').querySelector('fieldset');
    const tuning=el('tuning').querySelector('fieldset');
    tuning.disabled=group.disabled=el('prepare').disabled=el('train').disabled=true;
    button.disabled=chooser.disabled=true;
    if(estimate)estimate.disabled=true;
    status.textContent='Refitting and evaluating…';
    const form=new FormData();
    form.append('file',file);
    form.append('filters',filters);
    form.append('target',target);
    form.append('excluded',JSON.stringify([...omittedInputs]));
    form.append('task',data.task);
    form.append('model',chooser.value);
    if(estimate?.checked)form.append('estimate','true');
    try{
      const response=await fetch('/ml/finalize',{method:'POST',body:form,signal:controller.signal});
      const result=await response.json();
      if(controller.signal.aborted)return;
      if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Check the model and data.');
      result.search=data.search;
      const action=el('recommendation').querySelector('button');
      if(action){
        action.nextElementSibling.textContent='The final test has been used. The choice is locked.';
        action.remove();
      }
      el('tuning').querySelector('[role=status]').textContent='Tuning is locked because the final test has been used.';
      result.excludedInputs=[...omittedInputs];
      history.set(key,result);
      lockPicker();
      show(result);
    }catch(error){
      if(controller.signal.aborted)return;
      status.textContent=error.message;
      tuning.disabled=group.disabled=button.disabled=chooser.disabled=false;
      if(estimate)estimate.disabled=false;
    }finally{
      if(!controller.signal.aborted)el('prepare').disabled=el('train').disabled=false;
    }
  };

  function show(result){
    root.replaceChildren();
    updateModelQuestions({...modelState,final:result});
    const {selected,baseline}=result;
    node(root,'h2','Final test · '+displayName(result.target)+' · '+selected.name);
    const cards=node(root,'div',undefined,'prepCounts');
    const labels=classification?['Accuracy','Macro F1']:['MAE','RMSE'];
    for(const [label,value] of [['Training rows',formatNumber(result.training_rows)],
        ['Test rows',formatNumber(result.test_rows)],...labels.map((l,i)=>['Test '+l,format(selected.metrics[i])])]){
      const card=node(cards,'div');
      node(card,'small',label);
      node(card,'b',value);
    }
    const table=node(node(root,'div',undefined,'evalScroll'),'table');
    const head=node(node(table,'thead'),'tr');
    for(const title of ['Test results',...labels,classification?'Correct':'R²'])node(head,'th',title).scope='col';
    const body=node(table,'tbody');
    const same=selected.name===baseline.name;
    for(const item of same?[baseline]:[baseline,selected]){
      const row=node(body,'tr');
      node(row,'th',item.name).scope='row';
      for(const v of item.metrics)node(row,'td',format(v));
      node(row,'td',classification?formatNumber(item.correct):item.r2===null?'Undefined':item.r2.toFixed(3));
    }
    const insight=result.interpretation;
    const better=insight.primary_win;
    const card=node(root,'div',undefined,'interpretation');
    node(card,'small','HOW TO READ THE RESULTS');
    node(card,'h3',insight.headline,insight.mixed?'mixed':'');
    node(card,'p',insight.summary+' '+insight.detail);
    const chosen=data.models.find(m=>m.name===selected.name);
    const validationDelta=chosen.metrics[0]-data.models[0].metrics[0];
    const validationWin=classification?validationDelta>0:validationDelta<0;
    if(!same && validationWin!==better){
      const metric=classification?'accuracy':'MAE';
      node(card,'p',validationWin?
        'The model beat the baseline on validation '+metric+', but that advantage disappeared on the final test.':
        'The model beat the baseline on test '+metric+' only. The advantage was absent on validation rows.','mixed');
    }
    if(!same && chosen.detail.large_gap)
      node(card,'p','Possible overfitting. The model performed worse on validation rows than on the rows used to fit it.','mixed');
    node(card,'b','What to check next');
    node(card,'p',insight.action);
    node(card,'small','These results describe one split. Keep the model choice fixed and use fresh data to evaluate future changes.');
    buildReportDownload(root,data,result,reportPrep);
    if(!same)buildModelDownload(root,result);
    buildScenarios(panel,result,same,better);
    if(!same)buildBatch(panel,result);
  }
}

let importanceController;
function importancePanel(root,data){
  const panel=node(root,'div');
  panel.id='importance';
  const cache=new Map();
  reportImportance.set(data,cache);
  let current=-1;
  return function update(index){
    if(index===current)return;
    current=index;
    updateModelQuestions({...modelState,index,importance:cache.get(index)});
    importanceController?.abort();
    panel.replaceChildren();
    const selected=data.models[index];
    node(panel,'h2','Feature importance · '+selected.name);
    if(index===0){
      node(panel,'p','The baseline ignores all inputs. Choose a trained model under Inspect model to explore its predictors.');
      return;
    }
    const classification=data.task==='classification';
    const measure=classification?'drop in accuracy in percentage points (pp)':'increase in mean absolute error (MAE)';
    node(panel,'p','Shuffle one input at a time and measure the '+measure+'. This uses validation rows only.');
    if(cache.has(index)){draw(cache.get(index));return;}
    const button=node(panel,'button','Calculate feature importance');
    const status=node(panel,'p');
    status.setAttribute('role','status');
    button.onclick=async()=>{
      const controller=new AbortController();
      importanceController=controller;
      button.disabled=true;
      status.textContent='Refitting the validation model and shuffling inputs…';
      const form=new FormData();
      form.append('file',originalFile);
      form.append('filters',JSON.stringify([...activeFilters]));
      form.append('target',el('target').value);
      form.append('excluded',JSON.stringify([...omittedInputs]));
      form.append('task',data.task);
      form.append('model',selected.name);
      try{
        const response=await fetch('/ml/importance',{method:'POST',body:form,signal:controller.signal});
        const result=await response.json();
        if(controller.signal.aborted)return;
        if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Check your data and model.');
        cache.set(index,result);
        updateModelQuestions({...modelState,index,importance:result});
        button.remove();
        status.remove();
        draw(result);
      }catch(error){
        if(controller.signal.aborted)return;
        status.textContent=error.message;
        button.disabled=false;
      }
    };

    function draw(result){
      const rows=result.features;
      const number=v=>v.toLocaleString('en-US',{maximumSignificantDigits:4})+(classification?' pp':'');
      const min=Math.min(0,...rows.map(row=>row.mean));
      const max=Math.max(0,...rows.map(row=>row.mean));
      const span=max-min||1;
      const zero=-100*min/span;
      node(panel,'small',formatNumber(result.validation_rows)+' validation rows · '+result.repeats+
        ' shuffles per input · Select a row to see how much the result varied.');
      for(const row of rows){
        const detail=node(panel,'details');
        const summary=node(detail,'summary');
        node(summary,'span',displayName(row.column)).title=row.column;
        const scale=node(summary,'span',undefined,'scale');
        scale.style.setProperty('--zero',zero+'%');
        const bar=node(scale,'i');
        bar.style.left=(zero+100*Math.min(0,row.mean)/span)+'%';
        bar.style.width=(100*Math.abs(row.mean)/span)+'%';
        bar.style.background=row.mean<0?'var(--orange)':'var(--green)';
        node(summary,'b',(row.mean>0?'+':'')+number(row.mean));
        node(detail,'small','Standard deviation across shuffles · '+number(row.spread)+'. '+
          (row.mean>0?'Predictions got worse on average when this input was shuffled.':
           row.mean<0?'Predictions improved on average after shuffling. This can happen by chance.':
           'The average score stayed the same.'));
      }
      const weak=classification?selected.metrics[0]<=data.models[0].metrics[0]:selected.metrics[0]>=data.models[0].metrics[0];
      if(weak)node(panel,'p','This model did not beat the validation baseline on the primary metric. Interpret the ranking cautiously.','warning');
      node(panel,'p','Positive values mean the model performed worse after shuffling. Negative values mean it performed better. Related inputs can mask each other’s importance. These scores do not establish cause and effect.');
    }
  };
}

let scenarioController;
function showUncertainty(card,data,config,format,percent){
  if(!data.probabilities && !config.interval)return;
  const panel=node(card,'div',undefined,'uncertainty');
  if(data.probabilities){
    node(panel,'h3','How close was the decision?');
    const [first,second]=[...data.probabilities].sort((a,b)=>b.probability-a.probability);
    const gap=(first.probability-second.probability)*100;
    const gapText=gap>0 && gap<0.01?'<0.01':gap.toFixed(2);
    node(panel,'b',gap===0?'Top classes tied':gapText+' percentage points apart');
    node(panel,'p',first.label+' · '+percent(first.probability)+' vs '+second.label+' · '+percent(second.probability));
    node(panel,'small','A small gap means the model gave the two leading classes similar probabilities. Even a wide gap can be wrong. These probabilities may be poorly calibrated.');
    return;
  }
  const {unavailable,radius,rows,percentile,folds}=config.interval;
  node(panel,'h3','Estimated prediction interval');
  if(unavailable){node(panel,'p',unavailable,'caution');return;}
  if(data.outside.length){
    node(panel,'p','Interval hidden because an input is outside the training range. Fold errors may understate uncertainty here.','caution');
    return;
  }
  const low=data.value-radius, high=data.value+radius;
  if(!Number.isFinite(low)||!Number.isFinite(high)||format(low)===format(high)){
    node(panel,'p','The interval cannot be shown reliably at this precision.');
    return;
  }
  node(panel,'b',format(low)+' to '+format(high));
  node(panel,'p','Prediction ± '+format(radius)+' · '+formatNumber(rows)+' training rows · '+folds+' folds');
  node(panel,'small','At least '+percentile+'% of the training rows had an absolute error within this margin when scored by a model fitted on other folds.');
  const details=node(panel,'details');
  node(details,'summary','How to read this interval');
  node(details,'p','DataPilot uses the same error margin for every in-range prediction from this model. Individual errors may be larger. Model selection and tuning can make the estimate optimistic. The final test rows played no part in calculating it.');
  node(details,'p','This estimate assumes new rows resemble independent training examples. The endpoints can extend beyond the observed target range.');
}

function showContributions(card,info,format,percent){
  const root=node(card,'div',undefined,'localWhy');
  node(root,'h3','Why this prediction?');
  if(!info){
    node(root,'p','The model returned a prediction, but the individual changes could not be calculated reliably.');
    return;
  }
  const probability=info.label!==null;
  const score=probability?percent:format;
  const signed=value=>{
    const n=probability?100*value:value;
    if(!n)return probability?'0 pp':'0';
    const abs=Math.abs(n);
    const digits=abs<0.001?'<0.001':abs.toLocaleString('en-US',{maximumFractionDigits:3});
    return (n>0?'+':'−')+digits+(probability?' pp':'');
  };
  node(root,'p',probability?'Each bar shows a change in the probability of “'+info.label+'” in percentage points (pp).':
    'Each bar shows how much an input added to or subtracted from the prediction.');
  const cards=node(root,'div',undefined,'prepCounts');
  for(const [label,value] of [['At training defaults',score(info.base)],['Net change',signed(info.actual-info.base)],
      ['With your inputs',score(info.actual)]]){
    const box=node(cards,'div');
    node(box,'small',label);
    node(box,'b',value);
  }
  if(!info.items.length){
    node(root,'p','All inputs match the training defaults. Change an input above and predict again to see its contribution.');
    return;
  }
  node(root,'small','Compared with training medians and most frequent categories. Unchanged inputs contribute zero.');
  const max=Math.max(...info.items.map(item=>Math.abs(item.effect)))||1;
  const main=node(root,'div');
  let more;
  info.items.forEach((item,i)=>{
    if(i===6){
      more=node(root,'details');
      node(more,'summary','Show remaining inputs ('+(info.items.length-6)+')');
    }
    const line=node(more||main,'div',undefined,'effectRow');
    const label=node(line,'div',displayName(item.name));
    node(label,'small',format(item.reference)+' → '+format(item.input));
    const track=node(line,'div',undefined,'effectTrack');
    track.setAttribute('aria-hidden','true');
    const bar=node(track,'div');
    const width=Math.abs(item.effect)/max*50;
    bar.style.width=width+'%';
    bar.style.left=(item.effect<0?50-width:50)+'%';
    const direction=item.effect<0?'var(--orange)':item.effect>0?'var(--green)':'var(--soft)';
    bar.style.background=direction;
    node(line,'b',signed(item.effect)).style.color=direction;
  });
  const how=node(root,'details');
  node(how,'summary','How these contributions work');
  node(how,'p','Starting from the training defaults, DataPilot changes inputs to your values one at a time and averages each step’s effect over '+
    (info.orders?info.orders+' sampled orders. These contributions are estimates.':'all possible orders using the Shapley formula.')+
    ' Contributions add up to the net change before rounding. Different defaults can give different explanations.');
  node(how,'p','Some input combinations may be unrealistic, especially for related features. These values explain the model’s behavior and do not establish cause and effect.');
}

function buildScenarios(panel,result,same,better){
  const config=result.predictor;
  const root=node(panel,'div');
  root.id='scenarios';
  const name=displayName(result.target);
  const numeric=result.task==='regression';
  const format=value=>typeof value==='number'?value.toLocaleString('en-US',{maximumSignificantDigits:7}):value;
  const percent=value=>(100*value).toFixed(2)+'%';
  node(root,'h2','What if? · '+name);
  if(same){
    node(root,'p',result.selected.name+' always predicts '+format(config.constant)+'. It ignores the inputs, so every scenario has the same result.','comparison');
    return;
  }
  node(root,'p',result.selected.name+' · '+formatNumber(result.training_rows)+' training rows. Start with training medians and most frequent categories, then change one input to compare predictions.');
  if(!better)node(root,'p','This model did not beat the baseline on test '+(numeric?'MAE':'accuracy')+'. Treat these estimates cautiously.','caution');
  const form=node(root,'form');
  const grid=node(form,'div',undefined,'taskFields');
  const controls=config.fields.map(f=>{
    const label=node(grid,'label',displayName(f.name));
    const number=f.kind==='number';
    const input=node(label,number?'input':'select');
    if(number){
      input.type='number';
      input.step='any';
      input.required=true;
      node(label,'small','Training range '+format(f.min)+' to '+format(f.max));
    }else{
      for(const choice of f.choices)input.add(new Option(choice,choice));
    }
    input.value=String(f.default);
    return input;
  });
  const actions=node(form,'div',undefined,'actions');
  const run=node(actions,'button','Predict '+name);
  run.type='submit';
  const reset=node(actions,'button','Reset inputs');
  reset.type='button';
  const output=node(root,'div');
  output.setAttribute('aria-live','polite');
  node(root,'small','Estimates describe model behavior. Changes do not establish cause and effect. Models stay in server memory for up to 30 minutes, limited to the four most recent models. Reloading the page ends access.');
  let previous;
  function clear(){
    scenarioController?.abort();
    output.replaceChildren();
    run.disabled=false;
  }
  form.oninput=clear;
  reset.onclick=()=>{
    clear();
    previous=undefined;
    controls.forEach((control,i)=>control.value=String(config.fields[i].default));
  };
  form.onsubmit=async event=>{
    event.preventDefault();
    clear();
    const controller=new AbortController();
    scenarioController=controller;
    const values=Object.fromEntries(config.fields.map((f,i)=>[f.name,
      f.kind==='number'?controls[i].valueAsNumber:controls[i].value]));
    const body=new FormData();
    body.append('key',config.key);
    body.append('inputs',JSON.stringify(values));
    body.append('explain','true');
    run.disabled=true;
    output.textContent='Predicting…';
    try{
      const response=await fetch('/ml/predict',{method:'POST',body,signal:controller.signal});
      const data=await response.json();
      if(controller.signal.aborted)return;
      if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'Check your inputs.');
      output.replaceChildren();
      const card=node(output,'div',undefined,'answer');
      node(card,'small','Predicted '+name);
      node(card,'strong',format(data.value));
      if(numeric){
        const [low,high]=config.target_range;
        if(data.outside_target)node(card,'p','This prediction falls outside the observed training values for '+name+' ('+format(low)+' to '+format(high)+'). Check whether it is plausible.','caution');
      }
      if(data.outside.length)node(card,'p','Outside the training range · '+data.outside.map(displayName).join(', ')+'. This estimate may be unreliable.','caution');
      if(numeric){
        node(card,'small','Average absolute error on the final test · '+format(result.selected.metrics[0]));
      }else{
        for(const item of data.probabilities){
          const line=node(card,'div',undefined,'prob');
          node(line,'span',item.label);
          const bar=node(line,'progress');
          bar.max=1;
          bar.value=item.probability;
          bar.setAttribute('aria-label',item.label);
          node(line,'b',percent(item.probability));
        }
        node(card,'small','Final test accuracy was '+percent(result.selected.metrics[0])+'.');
      }
      showUncertainty(card,data,config,format,percent);
      if(previous){
        const changes=config.fields.filter(f=>values[f.name]!==previous.values[f.name]);
        const delta=numeric?data.value-previous.value:0;
        node(card,'p','Previous prediction · '+format(previous.value)+(numeric?' · Change '+(delta>0?'+':'')+format(delta):''),'comparison');
        if(changes.length){
          const detail=node(card,'details');
          node(detail,'summary','Changed inputs ('+changes.length+')');
          for(const f of changes)node(detail,'p',displayName(f.name)+' · '+previous.values[f.name]+' → '+values[f.name]);
        }
      }
      showContributions(card,data.explanation,format,percent);
      previous={value:data.value,values};
    }catch(error){
      if(!controller.signal.aborted)output.textContent=error.message;
    }finally{
      if(!controller.signal.aborted)run.disabled=false;
    }
  };
}

let batchController;
function exportBatch(filename,records){
  function cell(value){
    let s=String(value);
    // Keep spreadsheet programs from evaluating user-provided text as formulas.
    if(typeof value==='string' && /^[=+@\-＝＋＠－]/u.test(s.trimStart()) &&
       !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(s))s="'"+s;
    return '"'+s.replaceAll('"','""')+'"';
  }
  const csv=records.map(row=>row.map(cell).join(',')).join('\r\n');
  const a=document.createElement('a');
  const url=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8'}));
  a.href=url;
  a.download=filename;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}

function buildBatch(panel,result){
  const root=node(panel,'section');
  root.id='batch';
  const {fields,key}=result.predictor;
  const target=displayName(result.target);
  node(root,'h2','Batch predictions · '+target);
  node(root,'p','Use '+result.selected.name+' to predict new rows. Download the template and replace the example with your data. Keep the column names. Extra columns stay in the download and are ignored by the model.');
  const actions=node(root,'div',undefined,'actions');
  const template=node(actions,'button','Download CSV template');
  template.type='button';
  template.onclick=()=>exportBatch('DataPilot-template.csv',[fields.map(f=>f.name),fields.map(f=>f.default)]);
  const file=node(actions,'input');
  file.type='file';
  file.accept='.csv';
  file.setAttribute('aria-label','CSV for batch predictions');
  const run=node(actions,'button','Predict rows');
  run.type='button';
  run.disabled=true;
  node(root,'small','UTF-8 CSV · Up to 5,000 rows, 100 columns and 2 MiB. Rows with blank inputs, invalid numbers or unknown categories are skipped. This uses the same temporary model as What if?');
  const output=node(root,'div');
  output.setAttribute('aria-live','polite');
  file.onchange=()=>{
    batchController?.abort();
    output.replaceChildren();
    run.disabled=!file.files.length;
  };
  run.onclick=async()=>{
    const upload=file.files[0];
    if(!upload)return;
    output.replaceChildren();
    if(upload.size>2097152){output.textContent='Choose a file of 2 MiB or less.';return;}
    const controller=new AbortController();
    batchController=controller;
    const body=new FormData();
    body.append('key',key);
    body.append('file',upload);
    run.disabled=true;
    output.textContent='Predicting rows…';
    try{
      const response=await fetch('/ml/predict/batch',{method:'POST',body,signal:controller.signal});
      const data=await response.json();
      if(controller.signal.aborted)return;
      if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'Check your CSV.');
      output.replaceChildren();
      node(output,'p',formatNumber(data.rows.length)+' rows · '+formatNumber(data.ok)+' OK · '+formatNumber(data.warning)+' with warnings · '+formatNumber(data.skipped)+' skipped','comparison');
      node(output,'small','First '+Math.min(10,data.rows.length)+' rows in file order. The download includes every row and its status.'+(result.task==='classification'?' Class probabilities are fractions from 0 to 1 and may be poorly calibrated.':''));
      const table=node(node(output,'div',undefined,'evalScroll'),'table');
      const head=node(node(table,'thead'),'tr');
      for(const title of ['Row','Predicted '+target,'Status','Notes'])node(head,'th',title).scope='col';
      const tbody=node(table,'tbody');
      data.rows.slice(0,10).forEach(([, [value,status,notes]],i)=>{
        const tr=node(tbody,'tr');
        node(tr,'th',String(i+1)).scope='row';
        node(tr,'td',typeof value==='number'?value.toLocaleString('en-US',{maximumSignificantDigits:7}):value||'—');
        node(tr,'td',status,status==='OK'?'lead':'caution');
        node(tr,'td',notes||'—');
      });
      const save=node(output,'button','Download results CSV');
      save.type='button';
      save.onclick=()=>exportBatch('DataPilot-predictions.csv',[data.header,...data.rows.map(([original,scores])=>original.concat(scores))]);
      node(output,'small','Formula-like text is prefixed with an apostrophe for spreadsheet safety.');
    }catch(error){
      if(!controller.signal.aborted)output.textContent=error.message;
    }finally{
      if(!controller.signal.aborted)run.disabled=false;
    }
  };
}

function buildModelDownload(root,result){
  const actions=node(root,'div',undefined,'mlExport');
  const button=node(actions,'button','Download model ZIP');
  button.type='button';
  const status=node(actions,'small');
  status.setAttribute('role','status');
  status.textContent='Save '+result.selected.name+' with preprocessing, input requirements and a Python example for offline predictions.';
  const details=node(root,'details');
  node(details,'summary','Using the model offline');
  node(details,'p','Extract the ZIP and open README.txt. In the extracted folder, edit input.json and run python predict.py --trusted in the same Python environment.');
  node(details,'p','Keep the archive private. It includes learned parameters, training statistics and category values. It stays on your device after the session ends. Only run exports you created and trust. Python and pickle files can execute code.');
  button.onclick=async()=>{
    button.disabled=true;
    status.textContent='Preparing model ZIP…';
    try{
      const body=new FormData();
      body.set('key',result.predictor.key);
      const response=await fetch('/ml/export',{method:'POST',body});
      if(response.status===410){
        status.textContent='This model is no longer in server memory. A previous download still works offline.';
        return;
      }
      if(!response.ok)throw Error();
      const blob=await response.blob();
      if(!actions.isConnected)return;
      const link=document.createElement('a');
      link.href=URL.createObjectURL(blob);
      link.download='DataPilot-model.zip';
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),30000);
      status.textContent='ZIP ready. Extract it and read README.txt before running the example.';
    }catch{
      status.textContent='Could not download the model. Check your connection and try again.';
    }finally{
      button.disabled=false;
    }
  };
}

function buildReportDownload(root,data,final,prep){
  const index=data.models.findIndex(m=>m.name===final.selected.name);
  const cache=reportImportance.get(data);
  const filters=[...activeFilters].map(([column,value])=>{
    const field=unfiltered.filter_options.find(f=>f.column===column);
    return field.name+' = '+(value===-1?'(Missing)':field.values[value]);
  });
  const context={filename:originalFile.name,rows:source.rows,total:source.total_rows,
    columns:source.columns.length,filters};
  const actions=node(root,'div',undefined,'mlExport');
  const button=node(actions,'button','Download ML report');
  button.type='button';
  const status=node(actions,'small');
  status.setAttribute('role','status');
  status.textContent=index===0?'PDF with final results and validation diagnostics. The baseline ignores all features.':
    'For feature importance, calculate it for '+final.selected.name+' under Inspect model before downloading.';
  button.onclick=async()=>{
    const controller=new AbortController();
    reportController=controller;
    button.disabled=true;
    status.textContent='Preparing PDF…';
    try{
      const importance=cache?.get(index);
      const snapshot={...context,prep,importance,target:data.target,task:data.task,
        fit_rows:data.fit_rows,validation_rows:data.validation_rows,reserved_rows:data.reserved_rows,
        models:data.models.map((m,i)=>({name:m.name,metrics:m.metrics,detail:i===index?m.detail:undefined})),
        final:{target:final.target,task:final.task,training_rows:final.training_rows,
          test_rows:final.test_rows,baseline:final.baseline,selected:final.selected}};
      const response=await fetch('/ml/report',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify(snapshot),signal:controller.signal});
      if(!response.ok)throw Error('Could not generate the report. Check the model results and retry.');
      const blob=await response.blob();
      if(controller.signal.aborted)return;
      const link=document.createElement('a');
      link.href=URL.createObjectURL(blob);
      link.download='DataPilot-ML-report.pdf';
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),30000);
      status.textContent=importance?'PDF ready with feature importance for '+final.selected.name+'.':
        index===0?'Baseline report ready.':'PDF ready without feature importance. Calculate it for '+final.selected.name+' to include it.';
    }catch(error){
      if(!controller.signal.aborted)status.textContent=error.message;
    }finally{
      if(!controller.signal.aborted)button.disabled=false;
    }
  };
}

function showQuality(panel,quality,task){
  const root=node(panel,'div',undefined,'quality');
  const issues=quality.issues;
  const review=issues.filter(item=>item.level!=='Excluded').length;
  node(root,'h2','Data quality checks');
  node(root,'small',formatNumber(quality.rows)+' training rows · Before filling missing values · Reserved test rows excluded');
  const status=node(root,'p',review?review+' '+(review===1?'finding needs':'findings need')+' review before training.':
    (issues.length?'Only previously excluded columns were flagged.':'No issues flagged by these checks.'),review?'pending':'clear');
  status.setAttribute('role','status');
  for(const item of issues){
    const box=node(root,'details');
    box.open=item.level==='Priority';
    const summary=node(box,'summary');
    node(summary,'b',item.title);
    node(summary,'span',item.level,item.level==='Excluded'?'clear':'pending');
    node(summary,'small',item.evidence);
    node(box,'p',item.impact);
    node(box,'b','What to check');
    node(box,'p',item.action);
  }
  const rules=node(root,'details',undefined,'rules');
  node(rules,'summary','How these checks work');
  node(rules,'p','These are screening rules. They cannot establish leakage or guarantee model quality. The checks do not change the data or block training.');
  node(rules,'p','We flag fewer than 100 training rows, at least 30% missing values in an input, exact duplicate rows, likely ID names and excluded target copies. Numeric predictor pairs need at least 30 complete rows and absolute Pearson correlation of 0.95 or more.');
  node(rules,'p',task==='classification'?
    'We flag classes with fewer than 10 rows or a largest class at least four times the smallest. A possible leak maps 2–20 repeated values to single classes across all classes, with at least three rows per value and coverage of at least 90% and 30 rows.':
    'We flag possible leakage when an input and target have absolute Pearson correlation of at least 0.995 across at least 90% of training rows and at least 30 complete pairs.');
}

let stabilityController;
function buildStability(panel,classification,format,onScores){
  const root=node(panel,'div');
  root.id='stability';
  const metric=classification?'accuracy':'MAE';
  const other=classification?'Macro F1':'RMSE';
  node(root,'h2','Model stability');
  node(root,'p','Compare the original models across five folds to get a recommendation. Each fold learns its own preprocessing. The final test stays separate.');
  const run=node(root,'button','Run 5-fold cross-validation');
  run.type='button';
  const status=node(root,'p');
  status.setAttribute('role','status');
  const output=node(root,'div');
  run.onclick=async()=>{
    const controller=new AbortController();
    stabilityController=controller;
    const form=new FormData();
    form.append('file',originalFile);
    form.append('filters',JSON.stringify([...activeFilters]));
    form.append('target',el('target').value);
    form.append('excluded',JSON.stringify([...omittedInputs]));
    form.append('task',el('task').value);
    run.disabled=true;
    status.textContent='Fitting the models and baseline five times…';
    try{
      const response=await fetch('/ml/cross-validate',{method:'POST',body:form,signal:controller.signal});
      const result=await response.json();
      if(controller.signal.aborted)return;
      if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Unable to complete cross-validation.');
      status.textContent=formatNumber(result.training_rows)+' training rows · '+(classification?'Stratified folds':'Shuffled folds')+
        ' · '+formatNumber(result.reserved_rows)+' test rows set aside';
      render(result);
      onScores(result);
      run.hidden=true;
    }catch(error){
      if(controller.signal.aborted)return;
      output.replaceChildren();
      status.textContent=error.message;
      run.disabled=false;
    }
  };

  function table(parent,labels,caption){
    const wrap=node(parent,'div',undefined,'scoreScroll');
    const grid=node(wrap,'table');
    grid.setAttribute('aria-label',caption);
    const head=node(node(grid,'thead'),'tr');
    for(const label of labels)node(head,'th',label).scope='col';
    return node(grid,'tbody');
  }
  function render(result){
    const rows=result.models;
    const baseline=rows[0];
    const best=rows.reduce((a,b)=>(classification?b.mean[0]>a.mean[0]:b.mean[0]<a.mean[0])?b:a);
    const winners=rows.filter(m=>m.mean[0]===best.mean[0]);
    const body=table(output,['Model','Mean '+metric,'Mean '+other,'SD of '+metric,'Wins vs baseline'],'Cross-validation averages');
    for(const m of rows){
      const row=node(body,'tr');
      if(winners.includes(m))row.className='lead';
      node(row,'th',m.name).scope='row';
      for(const value of m.mean)node(row,'td',format(value));
      node(row,'td',classification?(100*m.spread).toFixed(2)+' pp':format(m.spread));
      node(row,'td',m===baseline?'—':m.wins+' / 5');
    }
    const lead=winners.length>1?'Several predictors tied for the best mean '+metric+'.':
      best===baseline?'The baseline had the best mean '+metric+'.':
      best.name+' had the best mean '+metric+' and beat the baseline in '+best.wins+' of 5 folds.';
    node(output,'p',lead+' See the recommendation below for the comparison across folds.','comparison');
    node(output,'small','Each fold counts equally. Wins count folds with '+(classification?'higher accuracy':'lower MAE')+
      ' than the baseline. A smaller standard deviation (SD) means less variation across folds.'+
      (classification?' Accuracy SD is in percentage points (pp).':'')+' Low variation alone does not guarantee useful predictions.');
    const details=node(output,'details');
    node(details,'summary','Compare individual folds');
    const label=node(details,'label','Model ');
    const select=node(label,'select');
    rows.forEach((m,index)=>select.add(new Option(m.name,index)));
    select.value=String(rows.indexOf(best));
    const folds=table(details,['Fold','Rows',metric,other,'Baseline '+metric],'Scores by fold');
    select.onchange=()=>{
      folds.replaceChildren();
      rows[select.value].folds.forEach(([a,b],i)=>{
        const row=node(folds,'tr');
        node(row,'th',String(i+1)).scope='row';
        for(const value of [result.sizes[i],format(a),format(b),format(baseline.folds[i][0])])node(row,'td',value);
      });
    };
    select.onchange();
  }
}

let tuningController;
function buildTuning(panel,data,best,suggestion,classification,format){
  let cv,current;
  buildStability(panel,classification,format,result=>{
    cv=result;
    updateModelQuestions({...modelState,cv});
    showRecommendation(advice,cv,current,classification,format);
  });
  const root=node(panel,'div');
  root.id='tuning';
  node(root,'h2','Hyperparameter tuning');
  node(root,'p','Compare the original settings with three alternatives on the same five training folds. Each fold refits preprocessing. The final test stays separate.');
  const fields=node(root,'fieldset');
  fields.setAttribute('aria-label','Tune a model');
  const label=node(fields,'label','Model to tune');
  const select=node(label,'select');
  for(const m of data.models.slice(1))select.add(new Option(m.name,m.name));
  const run=node(fields,'button','Tune model');
  run.type='button';
  const hint=node(root,'small');
  select.onchange=()=>{
    hint.textContent=select.value==='Linear regression'?'Compare ordinary least squares with Ridge regression. Larger alpha values shrink coefficients more.':
      select.value==='Logistic regression'?'Larger alpha values shrink coefficients more.':
      'Depth limits how many decisions a tree can make along one path.';
  };
  const status=node(root,'p');
  status.setAttribute('role','status');
  const output=node(root,'div');
  const saved=savedTest();
  select.value=saved?.search?.family||best.name;
  select.onchange();
  const advice=node(panel,'div');
  advice.id='recommendation';
  const lower=node(panel,'div');
  function refresh(search){
    importanceController?.abort();
    const plot=lower.querySelector('.diagnostic');
    if(plot)Plotly.purge(plot);
    lower.replaceChildren();
    const extra=search?.validation;
    current={...data,search,models:extra?[...data.models,extra]:data.models};
    showRecommendation(advice,cv,current,classification,format);
    updateModelQuestions({data:current,cv,index:current.models.indexOf(extra||best)});
    buildEvaluation(lower,current,extra||best,classification,format);
    buildFinalTest(lower,current,suggestion,classification,format);
  }
  function show(search){
    output.replaceChildren();
    const [baseline,original]=search.models;
    const winner=search.models.find(m=>m.name===search.winner);
    const metric=classification?'accuracy':'MAE';
    node(output,'h3',search.family+' · '+formatNumber(search.training_rows)+' training rows');
    const table=node(node(output,'div',undefined,'scoreScroll'),'table');
    table.setAttribute('aria-label','Tuning results');
    const head=node(node(table,'thead'),'tr');
    for(const title of ['Configuration','Mean '+metric,classification?'Mean Macro F1':'Mean RMSE','Wins vs baseline'])
      node(head,'th',title).scope='col';
    const body=node(table,'tbody');
    for(const m of search.models){
      const row=node(body,'tr');
      if(m===winner)row.className='lead';
      node(row,'th',m===original?'Original · '+search.setting:m.name).scope='row';
      for(const score of m.mean)node(row,'td',format(score));
      node(row,'td',m===baseline?'—':m.wins+' / 5');
    }
    const diff=Math.abs(winner.mean[0]-original.mean[0]);
    const amount=classification?(100*diff).toFixed(2)+' percentage points':format(diff);
    node(output,'p',search.validation?winner.name+(classification?' raised mean accuracy by ':' reduced mean MAE by ')+amount+
      ' compared with the original. It is available under Inspect model and Final model.':
      'The original settings matched or beat all alternatives on mean '+metric+'.','comparison');
    if(classification?winner.mean[0]<=baseline.mean[0]:winner.mean[0]>=baseline.mean[0])
      node(output,'p','Even the best configuration did not beat the baseline on mean '+metric+'.','caution');
    node(output,'small','The search used the validation rows, so these scores may be optimistic. The original single-split suggestion stays unchanged. Running another search replaces this result.');
  }
  refresh(saved?.search);
  if(saved?.search)show(saved.search);
  if(saved){
    fields.disabled=true;
    status.textContent='Tuning is locked because the final test has been used.';
  }
  run.onclick=async()=>{
    const controller=new AbortController();
    tuningController=controller;
    fields.disabled=true;
    const finalButton=lower.querySelector('#finalTest button');
    finalButton.disabled=true;
    status.textContent='Comparing four configurations and a baseline across five folds…';
    const form=new FormData();
    form.append('file',originalFile);
    form.append('filters',JSON.stringify([...activeFilters]));
    form.append('target',el('target').value);
    form.append('excluded',JSON.stringify([...omittedInputs]));
    form.append('task',data.task);
    form.append('model',select.value);
    try{
      const response=await fetch('/ml/tune',{method:'POST',body:form,signal:controller.signal});
      const result=await response.json();
      if(controller.signal.aborted)return;
      if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Could not tune this model.');
      show(result);
      refresh(result);
      status.textContent='Search complete. Review the final model choice before using the test set.';
    }catch(error){
      if(!controller.signal.aborted)status.textContent=error.message;
    }finally{
      if(!controller.signal.aborted)fields.disabled=finalButton.disabled=false;
    }
  };
}

// Pure selection rule. Only training-fold scores and validation diagnostics enter here.
function recommendModel(cv,models,search){
  const classify=cv.task==='classification';
  const rows=cv.models.slice();
  const tuned=search?.validation && search.models.find(m=>m.name===search.validation.name);
  if(tuned)rows.push(tuned);
  const baseline=rows[0];
  const margin=classify?0.01:baseline.mean[0]*0.01;
  const options=rows.slice(1).map(m=>{
    const family=m===tuned?search.family:m.name;
    const complexity=/^(Linear|Logistic) regression$/.test(family)?1:family==='Decision tree'?2:3;
    return {...m,complexity,gap:models.find(x=>x.name===m.name).detail.large_gap,
      gain:(m.mean[0]-baseline.mean[0])*(classify?1:-1)};
  });
  const eligible=options.filter(m=>m.gain>0 && m.wins>=3);
  const top=Math.max(...eligible.map(m=>m.gain));
  const close=eligible.filter(m=>top-m.gain<=margin);
  close.sort((a,b)=>Number(a.gap)-Number(b.gap)||b.wins-a.wins||
    a.complexity-b.complexity||a.spread-b.spread||b.gain-a.gain);
  return {pick:close[0]||baseline,baseline,options,close,tuned};
}

function showRecommendation(root,cv,data,classification,format){
  root.replaceChildren();
  root.hidden=!cv;
  if(!cv)return;
  const {pick,baseline,options,close,tuned}=recommendModel(cv,data.models,data.search);
  const metric=classification?'accuracy':'MAE';
  const delta=v=>classification?(100*v).toFixed(2)+' pp':format(v);
  const base=pick===baseline;
  node(root,'small','MODEL RECOMMENDATION · 5 FOLDS');
  node(root,'h2',pick.name);
  const cards=node(root,'div',undefined,'prepCounts');
  for(const [title,value] of [['Mean '+metric,format(pick.mean[0])],['Baseline '+metric,format(baseline.mean[0])],
      ['Fold standard deviation',delta(pick.spread)],['Wins vs baseline',base?'—':pick.wins+' / 5']]){
    const card=node(cards,'div');
    node(card,'small',title);
    node(card,'b',value);
  }
  if(base){
    node(root,'p',options.some(m=>m.gain>0)?
      'Some models improved the average, but none of those beat the baseline in at least three folds.':
      'No candidate improved on the baseline’s mean '+metric+'.');
    node(root,'p',classification?'The majority baseline always predicts one class. Check minority-class recall before relying on it.':
      'The median baseline gives every row the same prediction. Check whether the available inputs capture what drives the target.');
  }else{
    node(root,'p','Compared with the baseline, mean '+metric+' was '+delta(pick.gain)+
      (classification?' higher.':' lower.')+' This model won in '+pick.wins+' of 5 folds.');
    if(close.length>1){
      const other=close[1];
      const reason=pick.gap!==other.gap?'it avoided a possible overfitting warning':
        pick.wins!==other.wins?'it beat the baseline more often':
        pick.complexity!==other.complexity?'it belongs to a simpler model family':
        pick.spread!==other.spread?'its fold scores varied less':
        pick.gain!==other.gain?'it had the better mean score':'it appeared first in the comparison';
      node(root,'p',other.name+' was close. '+pick.name+' ranked ahead because '+reason+'.');
    }
    if(pick.gap)node(root,'p','Possible overfitting. This model performed substantially worse on the original validation split than on its fitting rows.','caution');
    if(pick.spread>=pick.gain)node(root,'p','Fold scores varied by at least as much as the average improvement. The advantage may change on new data.','caution');
    if(classification && pick.mean[1]<baseline.mean[1])
      node(root,'p','Macro F1 fell below the baseline. Check results for each class.','caution');
  }
  if(tuned)node(root,'p',tuned.name+' was included. Tuning reused these folds, so its score may be optimistic.');
  const details=node(root,'details');
  node(details,'summary','How DataPilot chose');
  node(details,'p','A candidate must improve mean '+metric+' and beat the baseline in at least three folds. Within '+
    (classification?'one percentage point':'1% of baseline MAE')+' of the best qualifying score, we prefer no validation gap warning, then more wins, a simpler family (linear, tree, ensemble), lower standard deviation and finally better mean performance. These are practical rules for comparison.');
  node(details,'p','The gap warning uses the original validation split. '+(classification?
    'It flags an accuracy drop of at least 10 percentage points (pp) from fitting.':'It flags an MAE increase above 25% from fitting.'));
  const grid=node(node(details,'div',undefined,'scoreScroll'),'table');
  const head=node(node(grid,'thead'),'tr');
  for(const title of ['Candidate','Mean '+metric,'Wins','Possible overfit','Family'])node(head,'th',title).scope='col';
  const body=node(grid,'tbody');
  for(const item of options){
    const row=node(body,'tr');
    node(row,'th',item.name).scope='row';
    for(const text of [format(item.mean[0]),item.wins+'/5',item.gap?'Yes':'No',['','Linear','Tree','Ensemble'][item.complexity]])
      node(row,'td',text);
  }
  if(savedTest()){
    node(root,'small','The final test has already been used. The choice is locked.');
    return;
  }
  const apply=node(root,'button','Select for final test');
  apply.type='button';
  node(root,'small','This sets the dropdown only. You can still change the model before evaluation.');
  apply.onclick=()=>{
    const chooser=el('finalModel');
    if(!chooser||chooser.disabled)return;
    chooser.value=pick.name;
    chooser.focus();
    chooser.scrollIntoView({block:'center'});
  };
}

let redrawAnswerChart;
function clearAnswer(){
  const plot=el('askPlot');
  if(plot)Plotly.purge(plot);
  redrawAnswerChart=null;
  el('answer').replaceChildren();
}

function drawAnswerChart(parent,spec){
  const plot=node(parent,'div');
  plot.id='askPlot';
  plot.setAttribute('role','group');
  plot.setAttribute('aria-label',spec.kind+' chart · '+spec.yLabel+' by '+spec.xLabel);
  redrawAnswerChart=()=>{
    if(el('askData').hidden||!plot.isConnected)return;
    const css=getComputedStyle(document.body);
    const color=k=>css.getPropertyValue('--'+k).trim();
    const axis={automargin:true,gridcolor:color('edge'),zerolinecolor:color('soft'),type:'linear'};
    const title=s=>({text:safe(displayName(s)),standoff:12});
    const layout={height:350,margin:{l:48,r:18,t:32,b:44},showlegend:false,
      paper_bgcolor:color('bg'),plot_bgcolor:color('bg'),font:{color:color('soft'),size:12},
      xaxis:{...axis,title:title(spec.xLabel)},yaxis:{...axis,title:title(spec.yLabel)}};
    let trace;
    if(spec.kind==='bar'){
      // Use positions so identical display labels never collapse into a single bar.
      const labels=spec.x.map(safe), indices=labels.map((_,i)=>i);
      layout.height=Math.max(225,labels.length*34+94);
      layout.xaxis.title=title(spec.yLabel);
      layout.xaxis.rangemode='tozero';
      layout.yaxis={tickmode:'array',tickvals:indices,autorange:'reversed',type:'linear',
        ticktext:spec.x.map(s=>safe(s.length>18?s.slice(0,16)+'…':s)),automargin:true};
      trace={type:'bar',orientation:'h',x:spec.y,y:indices,customdata:labels,
        marker:{color:color('green')},hovertemplate:'%{customdata}<br>%{x}<extra></extra>'};
    }else if(spec.kind==='histogram'){
      const e=spec.edges;
      trace={type:'bar',x:spec.y.map((_,i)=>e[i]/2+e[i+1]/2),y:spec.y,
        width:spec.y.map((_,i)=>(e[i+1]-e[i])*.97),marker:{color:color('orange')},
        customdata:spec.y.map((_,i)=>'['+e[i]+', '+e[i+1]+(i===spec.y.length-1?']':')')),
        hovertemplate:'%{customdata}<br>%{y} rows<extra></extra>'};
      layout.yaxis.rangemode='tozero';
      if(Math.max(...spec.y)<10)layout.yaxis.dtick=1;
    }else{
      trace={type:'scatter',mode:'markers',x:spec.x,y:spec.y,
        marker:{color:color('green'),size:7,opacity:.58}};
    }
    Plotly.react(plot,[trace],layout,{responsive:true,displaylogo:false,
      toImageButtonOptions:{format:'png',filename:'DataPilot-Ask-Data'}});
  };
  redrawAnswerChart();
}

// Only answer from completed results for this comparison. Never initiate a fit or test.
function modelAnswer(text,state,follow=false){
  const q=text.toLowerCase().trim().replace(/[?.!]+$/,'').replace(/\s+/g,' ').replace(/^please /,'');
  const prompts=[
    ['pick',/^(?:which model (?:is best|performed best|should i (?:choose|use)|won)|best model|recommend a model|why this model|what model do you recommend)$/],
    ['compare',/^(?:compare (?:the |my )?models|show (?:the )?validation (?:results|scores)|validation results)$/],
    ['gap',/^(?:is (?:my |the )?model overfitting|which models? (?:are|is) overfitting|check (?:for )?overfitting|overfitting)$/],
    ['importance',/^(?:which (?:features?|inputs?) (?:matter(?:s)? most|are most important|is most important)|(?:show )?feature importance)$/],
    ['test',/^(?:(?:show |explain )?(?:my |the )?(?:final )?test (?:results|scores|accuracy|mae)|how did (?:my |the )?model perform on (?:the )?test (?:set|data)|did (?:my |the )?model beat the baseline on (?:the )?(?:final )?test)$/],
    ['cv',/^(?:how stable (?:is my model|are the models)|(?:show )?(?:cross[ -]validation results|model stability))$/],
    ['metric',/^(?:explain |what is |what does )(mae|rmse|accuracy|macro f1|r2|r²)(?: mean)?$/]
  ];
  let intent=prompts.find(([,pattern])=>pattern.test(q))?.[0];
  if(!intent && follow)intent=new Map([['what about overfitting','gap'],['what about the final test','test'],
    ['what about the baseline',follow==='test'?'test':follow==='cv'?'cv':'compare'],['what about stability','cv']]).get(q);
  if(!intent)return null;
  const answer=(title,note,headers=[],rows=[])=>({answer:title,note,headers,rows,intent});
  if(!state)return answer('Train models first','Open Machine learning, choose a target, preview preprocessing and train models. Then return here to ask about the results.');
  const {data,cv,final,index,importance}=state;
  const cls=data.task==='classification', models=data.models;
  const labels=cls?['Accuracy','Macro F1']:['MAE','RMSE'];
  const fmt=x=>cls?(100*x).toFixed(2)+'%':x.toLocaleString('en-US',{maximumSignificantDigits:5});
  const scores=(m,key='metrics')=>[m.name,...m[key].slice(0,2).map(fmt)];
  const primary=labels[0], rule=cls?'Higher accuracy is better. Check Macro F1 for performance across classes.':'Lower errors are better. RMSE gives large errors more weight.';
  if(intent==='metric'){
    const key=q.match(/mae|rmse|accuracy|macro f1|r2|r²/)[0].replace('²','2');
    const meaning={
      mae:'Mean absolute error is the average distance between predictions and actual values, in target units. Lower is better.',
      rmse:'Root mean squared error gives larger errors more weight. Lower is better.',
      accuracy:'Accuracy is the percentage of correct predictions. A common class can dominate this number.',
      'macro f1':'Macro F1 averages class F1 scores equally. Each F1 combines precision and recall.',
      r2:'R² compares squared error with predicting the evaluation mean. One is perfect, zero matches that reference and negative values are worse.'
    };
    return answer(key==='r2'?'R²':key.toUpperCase(),meaning[key]);
  }
  if(intent==='test'){
    if(!final)return answer('No final test results yet','Choose your model using training and validation results first. Only evaluate on reserved rows once your choice is fixed.');
    if((cls && q.endsWith('mae'))||(!cls && q.endsWith('accuracy')))
      return answer('Different task','This '+data.task+' task reports '+labels.join(' and ')+'.');
    const {selected,baseline,interpretation:i}=final;
    const rows=selected.name===baseline.name?[baseline]:[baseline,selected];
    return answer('Final test · '+selected.name+' · '+final.test_rows+' rows',
      [i.headline+'.',i.summary,i.detail,i.action,'Use fresh data to evaluate future changes.'].join(' '),
      ['Model',...labels],rows.map(m=>scores(m)));
  }
  if(intent==='gap'){
    const rows=models.slice(1), count=rows.filter(m=>m.detail.large_gap).length;
    return answer('Possible overfitting · '+count+' of '+rows.length+' models flagged',
      'From fitting to validation, DataPilot flags '+(cls?'an accuracy drop of at least 10 percentage points.':'an MAE increase above 25%.')+' This is a screening rule. Check stability across folds.',
      ['Model','Fitting '+primary,'Validation '+primary,'Flagged'],rows.map(m=>[m.name,fmt(m.detail.fit),fmt(m.metrics[0]),m.detail.large_gap?'Yes':'No']));
  }
  if(intent==='importance'){
    const m=models[index];
    if(index===0)return answer(m.name,'The baseline ignores all inputs. Inspect a trained model to compare features.');
    if(!importance)return answer('Feature importance · '+m.name,'Under Inspect model, click Calculate feature importance for this model and ask again.');
    const unit=cls?'Accuracy drop (pp)':'MAE increase';
    const top=importance.features[0];
    const beats=cls?m.metrics[0]>models[0].metrics[0]:m.metrics[0]<models[0].metrics[0];
    return answer('Validation feature importance · '+m.name,
      (top?.mean>0?'Shuffling '+top.column.replaceAll('_',' ')+' hurt performance most. ':'No input showed a positive average contribution. ')+
      (beats?'':'This model did not beat the validation baseline. ')+
      'Based on '+importance.repeats+' shuffles per input. Related inputs can mask each other. This does not establish causation.',
      ['Input',unit],importance.features.map(f=>[f.column,f.mean.toLocaleString('en-US',{maximumSignificantDigits:4})]));
  }
  if(intent==='cv'||(intent==='pick'&&cv)){
    if(!cv)return answer('No stability results yet','Run 5-fold cross-validation under Machine learning to compare the models across training splits.');
    const {pick,baseline,options,tuned}=recommendModel(cv,models,data.search);
    const note=pick===baseline?'No candidate improved the average and won at least three folds.':
      'Mean '+primary+' was '+fmt(pick.mean[0])+' versus '+fmt(baseline.mean[0])+' for the baseline. It won '+pick.wins+' of 5 folds. Close scores also consider validation gaps, wins, simplicity and stability.';
    return answer('Five-fold recommendation · '+pick.name,note+(tuned?' Tuned scores may be optimistic.':'')+' Reserved test scores do not influence this ranking.',
      ['Model','Mean '+primary,cls?'SD (pp)':'SD of MAE','Wins vs baseline'],[baseline,...options].map(m=>
      [m.name,fmt(m.mean[0]),cls?(100*m.spread).toFixed(2):fmt(m.spread),m===baseline?'—':m.wins+'/5']));
  }
  const rows=models.slice(0,models.length-(data.search?.validation?1:0));
  const best=rows.reduce((a,b)=>(cls?b.metrics[0]>a.metrics[0]:b.metrics[0]<a.metrics[0])?b:a);
  const tied=rows.filter(m=>m.metrics[0]===best.metrics[0]);
  const title=tied.length>1?'Validation tie · '+tied.map(m=>m.name).join(', '):'Validation leader · '+best.name;
  return answer(title,'On '+data.validation_rows+' validation rows, the best original '+primary+' was '+fmt(best.metrics[0])+
    ' versus '+fmt(rows[0].metrics[0])+' for the baseline. '+rule+' This comparison uses one split.'+
    (data.search?.validation?' The tuned candidate is excluded because tuning used these rows.':''),
    ['Original model',...labels],rows.map(m=>scores(m)));
}

let modelState,refreshModelQuestions=()=>{};
function updateModelQuestions(state){
  modelState=state;
  refreshModelQuestions();
}

let questionRequest;
function showQuestions(){
  for(const id of ['overview','ml','layout','downloadPDF','skipped'])el(id).hidden=true;
  for(const id of ['overviewTab','chartsTab','mlTab'])el(id).setAttribute('aria-pressed','false');
  el('askData').hidden=false;
  redrawAnswerChart?.();
  el('askTab').setAttribute('aria-pressed','true');
  document.querySelector('h1').textContent='Ask Data';
}

function insightCards(parent,findings,openChart){
  const grid=node(parent,'div',undefined,'insightGrid');
  for(const item of findings){
    const card=node(grid,'article');
    node(card,'small',item.kind);
    node(card,'h4',item.title);
    node(card,'p',item.evidence);
    node(card,'b','What to check next');
    node(card,'p',item.advice);
    if(item.question){
      const button=node(card,'button','View chart →');
      button.setAttribute('aria-label','View chart for '+item.title);
      button.onclick=()=>openChart(item.question);
    }
  }
  const methods=node(parent,'details');
  node(methods,'summary','How DataPilot chose these findings');
  node(methods,'p','Local statistical rules use the current dashboard filters. Relationships are ordered by absolute Pearson correlation among the first eight varying numeric columns, excluding likely IDs. Each pair needs 30 complete rows. The overview shows one pair and the relationship view shows up to three.');
  node(methods,'p','An outlier lies more than 1.5 times the interquartile range below the first quartile or above the third. Columns need 20 finite values and a positive interquartile range. The overview shows the largest flagged share and the outlier view shows up to five. Category comparisons use at least 30 recorded values.');
}
function setupQuestions(data,filtering){
  questionRequest?.abort();
  el('askTab').onclick=showQuestions;
  const input=el('question'), output=el('answer'), examples=el('askExamples');
  const context=el('askContext'), next=el('askNext');
  let previous='',modelTopic=false;
  input.value='';
  context.hidden=true;
  next.replaceChildren();
  clearAnswer();
  examples.replaceChildren();
  el('askScope').textContent=formatNumber(data.rows)+' rows available · '+
    (activeFilters.size?'Dashboard filters applied':'All rows')+' · Answers use the full selection.';
  el('askColumns').textContent=data.columns.map(c=>c.name).join(' · ');
  const measures=data.columns.filter(c=>c.role==='numeric');
  const metric=measures.find(c=>/^(score|price|sales|revenue)$/i.test(c.name))||measures[0];
  const group=data.columns.find(c=>c.role==='categorical');
  const questions=[];
  if(metric){
    const name=displayName(metric.name);
    if(group)questions.push('Which '+displayName(group.name)+' has the highest average '+name+'?');
    questions.push('What is the median '+name+'?');
    const percent=measures.find(c=>/attendance.*percent/i.test(c.name));
    if(percent)questions.push('Show rows where '+displayName(percent.name)+' is below 75');
  }
  const charts=[];
  if(metric){
    const name=displayName(metric.name);
    if(group)charts.push('Bar chart of average '+name+' by '+displayName(group.name));
    charts.push('Plot the distribution of '+name);
    const other=measures.find(c=>c!==metric);
    if(other)charts.push('Scatter plot of '+displayName(other.name)+' vs '+name);
  }else if(group)charts.push('Bar chart of count rows by '+displayName(group.name));
  el('chartExamples').replaceChildren();
  for(const question of charts.filter(q=>q.length<=240))suggestion(el('chartExamples'),question);
  el('chartExamples').parentElement.hidden=!el('chartExamples').childElementCount;
  questions.push('How many rows are there?','Which columns have missing values?');
  const form=el('askForm');
  input.oninput=()=>{questionRequest?.abort();clearAnswer();};
  const preview=el('insightPreview'), actions=el('insightActions');
  const panel=el('insightPanel');
  if(!filtering)panel.open=false;
  preview.replaceChildren();
  actions.replaceChildren();
  function openFinding(q){
    panel.open=false;
    input.value=q;
    form.requestSubmit();
    output.scrollIntoView({block:'nearest'});
  }
  insightCards(preview,data.insights||[],openFinding);
  for(const q of ['Check data quality','Find outliers','Strongest relationships',
      ...(metric?['What is related to '+displayName(metric.name)+'?']:[])]){
    if(q.length<=240)node(actions,'button',q).onclick=()=>openFinding(q);
  }
  function suggestion(container,q){
    node(container,'button',q).onclick=()=>{
      input.value=q;
      form.requestSubmit();
    };
  }
  const prompts=el('modelPrompts');
  refreshModelQuestions=()=>{
    prompts.replaceChildren();
    if(modelTopic){
      modelTopic=false;
      context.hidden=true;
      next.replaceChildren();
      clearAnswer();
    }
    if(!modelState){
      node(prompts,'small','Train models in Machine learning to ask about their results.');
      return;
    }
    const {data,index,final}=modelState;
    node(prompts,'b','Ask about '+displayName(data.target)+' · '+data.task);
    node(prompts,'small','Inspecting '+data.models[index].name+(final?' · Final test completed':' · Final test pending'));
    const buttons=node(prompts,'div');
    for(const q of ['Which model is best?','Compare models','Check overfitting','Model stability','Which features matter most?','Explain final test results'])
      suggestion(buttons,q);
  };
  refreshModelQuestions();
  function setTopic(result){
    modelTopic=result.intent==='pick' && modelState?.cv?'cv':result.intent;
    if(modelTopic && modelState){
      result.topic=displayName(modelState.data.target)+' · Model results';
      result.followups=['What about the baseline?','What about overfitting?','What about the final test?',
        modelState.data.task==='classification'?'What is Macro F1?':'What is MAE?'];
    }
    previous=result.context;
    context.hidden=!previous&&!(modelTopic&&modelState);
    el('askTopic').textContent=result.topic+(result.focus?' · '+result.focus:'');
    next.replaceChildren();
    for(const q of result.followups)suggestion(next,q);
    node(next,'button','Clear context').onclick=()=>{
      questionRequest?.abort();
      previous='';
      modelTopic=false;
      input.value='';
      context.hidden=true;
      next.replaceChildren();
      clearAnswer();
      input.focus();
    };
  }
  for(const q of questions.filter(q=>q.length<=240))suggestion(examples,q);
  form.onsubmit=async event=>{
    event.preventDefault();
    questionRequest?.abort();
    const controller=new AbortController();
    questionRequest=controller;
    clearAnswer();
    try{
      let result=modelAnswer(input.value,modelState,modelTopic);
      if(result){
        result={...result,context:'',topic:'',followups:[]};
      }else{
        const body=new FormData();
        body.append('file',originalFile);
        body.append('filters',JSON.stringify([...activeFilters]));
        body.append('question',input.value);
        if(previous)body.append('previous',previous);
        output.textContent='Checking the selected rows…';
        const response=await fetch('/visualizations/ask',{method:'POST',body,signal:controller.signal});
        result=await response.json();
        if(controller.signal.aborted)return;
        if(!response.ok)throw Error(typeof result.detail==='string'?result.detail:'Check your question.');
      }
      setTopic(result);
      clearAnswer();
      if(result.followup)node(output,'small','Follow-up · '+input.value);
      if(result.intent)node(output,'small',modelState?'Machine learning · '+displayName(modelState.data.target):'Machine learning');
      else node(output,'small',result.condition?result.condition+' · '+formatNumber(result.matched)+' of '+
        formatNumber(result.scope)+' rows':formatNumber(result.scope)+' rows in selection');
      node(output,'h3',result.answer);
      node(output,'p',result.note);
      if(result.insights)insightCards(output,result.insights,openFinding);
      if(result.chart)drawAnswerChart(output,result.chart);
      if(result.rows.length){
        const container=result.chart?node(output,'details'):output;
        if(result.chart)node(container,'summary','View chart data');
        const scroll=node(container,'div','', 'answerScroll');
        scroll.tabIndex=0;
        const table=node(scroll,'table');
        const heading=node(node(table,'thead'),'tr');
        for(const name of result.headers)node(heading,'th',displayName(name)).scope='col';
        const tbody=node(table,'tbody');
        for(const values of result.rows){
          const row=node(tbody,'tr');
          for(const value of values)node(row,'td',value);
        }
      }
    }catch(error){
      if(controller.signal.aborted)return;
      clearAnswer();
      node(output,'span',error.message,'askError');
    }
  };
}
