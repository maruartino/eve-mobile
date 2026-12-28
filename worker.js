const ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
importScripts(ORT+'ort.webgpu.min.js','dsp.js');
ort.env.wasm.wasmPaths=ORT; ort.env.wasm.numThreads=1;
onmessage=async e=>{
  const {modelo,mix,semGPU}=e.data;
  try{
    postMessage({msg:'Abrindo o modelo...'});
    let ses,como='';
    const abre=p=>ort.InferenceSession.create(modelo,{executionProviders:[p],enableCpuMemArena:false,enableMemPattern:false});
    if(!semGPU&&navigator.gpu){try{ses=await abre('webgpu');como='GPU'}catch(err){}}
    if(!ses){ses=await abre('wasm');como='CPU'}
    const rede=async s=>{
      const r=await ses.run({[ses.inputNames[0]]:new ort.Tensor('float32',s,[1,4,DIMF,DIMT])});
      const o=r[ses.outputNames[0]],d=await o.getData();o.dispose?.();return d;
    };
    const t0=Date.now();
    postMessage({msg:`Separando (${como}). O primeiro pedaço demora mais.`,p:0});
    const voz=await separar(mix,rede,p=>{const f=(Date.now()-t0)/p*(1-p)/60000;postMessage({msg:`Separando (${como}). ${f>1?'Faltam uns '+Math.round(f)+' min.':'Falta pouco.'}`,p})});
    const inst=mix.map((x,c)=>x.map((v,i)=>v-voz[c][i]));
    let pico=1e-6;for(const v of [...voz,...inst])for(const x of v)pico=Math.max(pico,Math.abs(x));
    const g=Math.min(1,0.999/pico);
    postMessage({acapella:wav(voz,g),instrumental:wav(inst,g),como});
  }catch(err){postMessage({erro:String(err&&err.message||err)})}
};
function wav([l,r],g){
  const n=l.length,b=new ArrayBuffer(44+n*4),d=new DataView(b),t=(p,s)=>[...s].forEach((c,i)=>d.setUint8(p+i,c.charCodeAt(0)));
  t(0,'RIFF');d.setUint32(4,36+n*4,true);t(8,'WAVEfmt ');d.setUint32(16,16,true);d.setUint16(20,1,true);d.setUint16(22,2,true);
  d.setUint32(24,44100,true);d.setUint32(28,176400,true);d.setUint16(32,4,true);d.setUint16(34,16,true);t(36,'data');d.setUint32(40,n*4,true);
  const s=new Int16Array(b,44);
  for(let i=0;i<n;i++){s[2*i]=Math.max(-1,Math.min(1,l[i]*g))*32767;s[2*i+1]=Math.max(-1,Math.min(1,r[i]*g))*32767}
  return new Blob([b],{type:'audio/wav'});
}
