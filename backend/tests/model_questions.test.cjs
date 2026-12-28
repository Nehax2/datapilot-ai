// Run with node --test backend/tests/*.test.cjs
const test=require('node:test');
const assert=require('node:assert/strict');
const source=require('node:fs').readFileSync(require('node:path').join(__dirname,'../app/visualizations/overview.js'),'utf8');
const part=(a,b)=>source.slice(source.indexOf(a),source.indexOf(b,source.indexOf(a)));
const ask=require('node:vm').runInNewContext(part('function recommendModel(','function showRecommendation(')+
  part('function modelAnswer(','let modelState,')+'\nmodelAnswer');
function state(){
  const row=(name,value,gap=false)=>({name,metrics:[value,value+1],detail:{fit:2,large_gap:gap}});
  return {index:1,data:{task:'regression',validation_rows:32,
    models:[row('Median baseline',10),row('Linear regression',7),row('Decision tree',9,true)]}};
}
test('keeps data questions and orphan follow-ups out of the model flow',()=>{
  for(const q of ['What is related to Score?','What is the median Score?','What about the baseline?','Visualize this'])assert.equal(ask(q,state()),null);
  assert.match(ask('Compare models').answer,/Train models first/);
});
test('uses the original validation split and excludes tuning',()=>{
  const s=state();
  s.data.search={validation:{name:'Tuned',metrics:[1,2]}};
  s.data.models.push(s.data.search.validation);
  const a=ask('Which model is best?',s);
  assert.match(a.answer,/Linear regression/);
  assert.equal(a.rows.length,3);
});
test('classification maximizes accuracy and shows ties',()=>{
  const s=state();
  s.data.task='classification';
  s.data.models.forEach(m=>m.metrics=[.8,.5]);
  assert.match(ask('Compare models',s).answer,/tie/);
  s.data.models[2].metrics[0]=.9;
  const a=ask('Best model',s);
  assert.match(a.answer,/Decision tree/);
  assert.equal(a.rows[2][1],'90.00%');
});
test('reports stored gap flags and explains the metric',()=>{
  assert.match(ask('What about overfitting?',state(),'pick').answer,/1 of 2/);
  assert.match(ask('What does MAE mean?',state()).note,/target units/);
});
test('fold advice requires at least three wins',()=>{
  const s=state();
  s.cv={models:s.data.models.map(m=>({name:m.name,mean:m.metrics,wins:2,spread:.2}))};
  assert.match(ask('Which model is best?',s).answer,/Median baseline/);
  s.cv.models[1].wins=5;
  assert.match(ask('How stable are the models?',s).answer,/Linear regression/);
});
test('importance requires a calculation for the inspected model',()=>{
  const s=state();
  assert.match(ask('Feature importance',s).note,/Calculate/);
  s.importance={features:[{column:'Hours',mean:2}],repeats:5};
  assert.match(ask('Which features matter most?',s).note,/Hours/);
  s.index=0;
  assert.match(ask('Feature importance',s).note,/ignores/);
});
test('test results never fall back to validation and do not change the recommendation',()=>{
  const s=state();
  assert.match(ask('Explain final test results',s).answer,/No final/);
  const baseline={name:'Median baseline',metrics:[13,15]};
  s.final={baseline,selected:baseline,test_rows:40,interpretation:{headline:'Baseline',summary:'Chosen',detail:'',action:''}};
  const a=ask('What about the baseline?',s,'test');
  assert.equal(a.rows.length,1);
  assert.equal(a.rows[0][1],'13');
  assert.match(ask('Which model is best?',s).answer,/Linear regression/);
});
