// Mesmas contas do motor.py do EVE MP3 (modelo UVR-MDX-NET-Voc_FT).
const NFFT=7680, DIMF=3072, DIMT=256, HOP=1024, COMP=1.021, TAM=HOP*(DIMT-1), BORDA=NFFT/2;
const JAN=new Float32Array(NFFT).map((_,i)=>0.5-0.5*Math.cos(2*Math.PI*i/NFFT));
const NORMA=new Float32Array(TAM+NFFT);
for(let t=0;t<DIMT;t++)for(let i=0;i<NFFT;i++)NORMA[t*HOP+i]+=JAN[i]*JAN[i];
const CO=new Float64Array(NFFT),SE=new Float64Array(NFFT);
for(let i=0;i<NFFT;i++){CO[i]=Math.cos(-2*Math.PI*i/NFFT);SE[i]=Math.sin(-2*Math.PI*i/NFFT)}
// FFT de base mista: 7680 = 4*4*4*4*2*3*5
const FAT=[4,4,4,4,2,3,5];
const PERM=new Int32Array(NFFT);
(function p(dst,off,passo,n,f){if(n==1){PERM[dst]=off;return}const r=FAT[f],m=n/r;for(let q=0;q<r;q++)p(dst+q*m,off+q*passo,passo*r,m,f+1)})(0,0,1,NFFT,0);
const OR=new Float64Array(NFFT),OI=new Float64Array(NFFT),TR=new Float64Array(5),TI=new Float64Array(5);
function fft(re,im){
  for(let i=0;i<NFFT;i++){OR[i]=re[PERM[i]];OI[i]=im[PERM[i]]}
  let m=1;
  for(let f=FAT.length-1;f>=0;f--){
    const r=FAT[f],n=m*r,salto=NFFT/n;
    for(let b=0;b<NFFT;b+=n)for(let k=0;k<m;k++){
      for(let q=0;q<r;q++){const j=b+q*m+k,w=q*k*salto,c=CO[w],s=SE[w];TR[q]=OR[j]*c-OI[j]*s;TI[q]=OR[j]*s+OI[j]*c}
      for(let u=0;u<r;u++){let a=0,d=0;for(let q=0;q<r;q++){const w=(q*u%r)*(NFFT/r);a+=TR[q]*CO[w]-TI[q]*SE[w];d+=TR[q]*SE[w]+TI[q]*CO[w]}const j=b+u*m+k;OR[j]=a;OI[j]=d}
    }
    m=n;
  }
}
const RE=new Float64Array(NFFT),IM=new Float64Array(NFFT);
function espectro(ped){ // [esq,dir] de TAM amostras -> Float32 [4,DIMF,DIMT]
  const s=new Float32Array(4*DIMF*DIMT);
  for(let c=0;c<2;c++){
    const x=ped[c],y=new Float32Array(TAM+NFFT);
    y.set(x,BORDA);
    for(let i=0;i<BORDA;i++){y[i]=x[BORDA-i];y[BORDA+TAM+i]=x[TAM-2-i]}
    for(let t=0;t<DIMT;t++){
      for(let i=0;i<NFFT;i++){RE[i]=y[t*HOP+i]*JAN[i];IM[i]=0}
      fft(RE,IM);
      for(let k=3;k<DIMF;k++){const p=k*DIMT+t;s[2*c*DIMF*DIMT+p]=OR[k];s[(2*c+1)*DIMF*DIMT+p]=OI[k]}
    }
  }
  return s;
}
function onda(s){ // volta pra [esq,dir]
  return [0,1].map(c=>{
    const y=new Float32Array(TAM+NFFT);
    for(let t=0;t<DIMT;t++){
      RE.fill(0);IM.fill(0);
      for(let k=0;k<DIMF;k++){
        const p=k*DIMT+t,a=s[2*c*DIMF*DIMT+p],b=s[(2*c+1)*DIMF*DIMT+p];
        RE[k]=a;IM[k]=-b;                       // conjugado: a fft direta faz a inversa
        if(k){RE[NFFT-k]=a;IM[NFFT-k]=b}
      }
      fft(RE,IM);
      for(let i=0;i<NFFT;i++)y[t*HOP+i]+=OR[i]/NFFT*JAN[i];
    }
    const o=new Float32Array(TAM);
    for(let i=0;i<TAM;i++)o[i]=y[BORDA+i]/Math.max(NORMA[BORDA+i],1e-8);
    return o;
  });
}
async function separar(mix,rede,avisa){
  const n=mix[0].length,util=TAM-2*BORDA,passo=Math.floor(util*0.92),cr=util-passo,total=n+BORDA+util+TAM+util;
  const peso=new Float32Array(TAM).fill(1);
  peso.fill(0,0,BORDA);peso.fill(0,TAM-BORDA);
  for(let i=0;i<cr;i++)peso[BORDA+i]=(i+0.5)/cr;
  for(let i=0;i<cr;i++){const j=TAM-BORDA-cr+i;peso[j]=Math.min(peso[j],(cr-1-i+0.5)/cr)}
  const a=BORDA+util,voz=[new Float32Array(n),new Float32Array(n)],soma=new Float32Array(n),qtd=Math.floor((total-TAM)/passo)+1;
  for(let k=0;k<qtd;k++){
    const ini=k*passo,de=Math.max(0,a-ini),ate=Math.min(TAM,a+n-ini);
    if(ate>de){
      let alto=0;
      const ped=mix.map(x=>{const p=new Float32Array(TAM);for(let i=de;i<ate;i++){p[i]=x[ini+i-a];alto=Math.max(alto,Math.abs(p[i]))}return p});
      const y=alto>1e-4?onda(await rede(espectro(ped))):null;
      for(let i=de;i<ate;i++){const j=ini+i-a;soma[j]+=peso[i];if(y){voz[0][j]+=y[0][i]*peso[i];voz[1][j]+=y[1][i]*peso[i]}}
    }
    avisa((k+1)/qtd);
  }
  for(const v of voz)for(let i=0;i<n;i++)v[i]=v[i]/Math.max(soma[i],1e-6)*COMP;
  return voz;
}
if(typeof module!='undefined')module.exports={espectro,onda,separar,TAM};
