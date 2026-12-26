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
function startOverview(data){
  source=data;
  selected.clear();
  for(const [kind,ids] of Object.entries(data.dashboard.groups))selected.set(kind,ids[0]);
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
  showPage(true);
}
function showPage(overview){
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
    update();
  }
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
