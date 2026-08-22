document.addEventListener('DOMContentLoaded', ()=>{
  // Chart: Performance comparison (attractive styling and tooltips)
  const ctx = document.getElementById('perfChart').getContext('2d');
  const perfChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['LOCAL','NAIVE','ADAPTIVE-X'],
      datasets: [{
        label: 'Test R² (%)',
        data: [84.09,55.41,92.77],
        backgroundColor: ['rgba(120,130,140,0.12)','rgba(255,99,132,0.18)','rgba(93,224,198,0.95)'],
        borderColor: ['rgba(120,130,140,0.28)','rgba(255,99,132,0.6)','rgba(93,224,198,1)'],
        borderWidth:1,
        borderRadius:8
      }]
    },
    options: {
      responsive:true,
      plugins:{
        legend:{display:false},
        tooltip:{
          callbacks:{
            label: (ctx)=>`${ctx.dataset.data[ctx.dataIndex].toFixed(2)}% R²`
          }
        }
      },
      scales:{y:{beginAtZero:true,max:100,ticks:{callback:v=>v+"%"}}}
    }
  });

  // Pipeline nodes
  const nodes = Array.from(document.querySelectorAll('.pipeline-visual .node'));
  const pipelineLog = document.getElementById('pipelineLog');
  const runButtons = Array.from(document.querySelectorAll('#runBtn, #runBtn2, #runBtn3, #runBtn2'));
  const runBtnAll = Array.from(document.querySelectorAll('#runBtn, #runBtn2, #runBtn2'));

  // Steps messages (premium wording)
  const steps = [
    'Analyzing target...',
    'Comparing sources...',
    'Calculating feature similarity...',
    'Learning relationships...',
    'Ranking sources...',
    'Rejecting incompatible source...',
    'Transferring compatible knowledge...',
    'Training...',
    'Evaluation complete.'
  ];

  function setButtonsDisabled(v){
    document.querySelectorAll('button').forEach(b=>b.disabled = v);
  }

  function runPipeline(){
    setButtonsDisabled(true);
    pipelineLog.innerText = '';
    // clear node states
    nodes.forEach(n=>{n.classList.remove('active'); gsap.to(n,{scale:1,duration:0.2});});

    const tl = gsap.timeline({onComplete:()=>{ setButtonsDisabled(false); pipelineLog.innerText = 'Complete';
      // animate meters in source cards
      document.querySelectorAll('.meter').forEach(m=>{
        const v = parseFloat(m.dataset.value);
        gsap.to(m.querySelector('::after') || m, {duration:1});
      });
    }});

    steps.forEach((msg,i)=>{
      tl.call(()=>{
        pipelineLog.innerText = msg;
        const node = nodes[i];
        if(node){
          node.classList.add('active');
          gsap.fromTo(node,{scale:0.98,boxShadow:'0 0 0px rgba(0,0,0,0)'},{scale:1,boxShadow:'0 12px 30px rgba(123,97,255,0.06)',duration:0.6});
        }
      }, null, `+=0.6`);
    });
  }

  document.querySelectorAll('#runBtn, #runBtn2').forEach(b=>b.addEventListener('click', runPipeline));

  // animate compatibility meters
  document.querySelectorAll('.meter').forEach(m=>{
    const val = parseFloat(m.dataset.value);
    const inner = m;
    gsap.to(inner.querySelector('::after') || inner, {duration:0});
    // use a tween to set width via style
    gsap.to(m,{
      '--w': val + '%',
      duration:1.2,
      onUpdate:()=>{
        m.style.setProperty('--w', (gsap.getProperty(m,'--w')||0)+'%');
        m.querySelector('::after');
      },
      onStart:()=>{
        // set the ::after width directly by injecting a style
        m.style.setProperty('--meter-width', val + '%');
        m.querySelector('::after');
      }
    });
  });

  // Apply meter widths via direct style for compatibility
  document.querySelectorAll('.meter').forEach(m=>{
    const v = m.dataset.value;
    m.querySelectorAll('*');
    m.style.setProperty('--meter-width', v + '%');
    m.querySelector('::after');
    // directly create a child bar for reliable animation
    const bar = document.createElement('div');
    bar.className = 'meter-bar';
    bar.style.width = '0%';
    bar.style.height = '100%';
    bar.style.background = 'linear-gradient(90deg,var(--accent),var(--accent-2))';
    bar.style.borderRadius = '8px';
    bar.style.transition = 'width 1.2s ease';
    m.appendChild(bar);
    setTimeout(()=>{ bar.style.width = v + '%'; }, 200);
  });

  // Threshold slider interaction (purely visual)
  const slider = document.getElementById('thresholdSlider');
  const thresholdVal = document.getElementById('thresholdVal');
  slider.addEventListener('input', ()=>{ thresholdVal.innerText = slider.value; });

});

