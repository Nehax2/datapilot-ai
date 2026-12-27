// Optional browser-logic tests. Run with node --test backend/tests/recommendation.test.cjs
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const source=fs.readFileSync(path.join(__dirname,'../app/visualizations/overview.js'),'utf8');
const start=source.indexOf('function recommendModel(');
const end=source.indexOf('function showRecommendation(',start);
const recommend=vm.runInNewContext('('+source.slice(start,end)+')');
const row=(name,value,wins=5,spread=0)=>({name,mean:[value,0],wins,spread});
function choose(rows,gaps=[],search=null,task='regression'){
  const models=rows.map(({name})=>({name,detail:{large_gap:gaps.includes(name)}}));
  if(search?.validation)models.push(search.validation);
  return recommend({task,models:rows},models,search).pick.name;
}
const baseline=row('Median baseline',10,0);
test('requires strict improvement and a majority of folds',()=>{
  assert.equal(choose([baseline,row('Decision tree',10),row('Random forest',9,2)]),baseline.name);
});
test('classification maximizes accuracy',()=>{
  assert.equal(choose([row('Majority baseline',.6),row('Decision tree',.7,3)],[],null,'classification'),'Decision tree');
});
test('close contenders favor a smaller validation gap warning risk',()=>{
  assert.equal(choose([baseline,row('Decision tree',8),row('Random forest',8.05)],['Decision tree']),'Random forest');
});
test('consistent wins break a close tie before complexity',()=>{
  assert.equal(choose([baseline,row('Linear regression',8,3),row('Random forest',8.05)]),'Random forest');
});
test('simpler family only gets preference within the margin',()=>{
  const linear=row('Linear regression',8.05);
  assert.equal(choose([baseline,linear,row('Random forest',8)]),linear.name);
  assert.equal(choose([baseline,linear,row('Random forest',7)]),'Random forest');
});
test('spread separates otherwise similar ensembles',()=>{
  assert.equal(choose([baseline,row('Gradient boosting',8,5,1),row('Random forest',8.01,5,.1)]),'Random forest');
});
test('includes only a selectable tuning winner',()=>{
  const original=row('Decision tree',9);
  const variant=row('Decision tree (depth=4)',7);
  const search={family:original.name,models:[baseline,original,variant]};
  assert.equal(choose([baseline,original],[],search),original.name);
  search.validation={name:variant.name,detail:{large_gap:false}};
  assert.equal(choose([baseline,original],[],search),variant.name);
});
