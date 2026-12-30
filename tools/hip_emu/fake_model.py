"""Writes a 7-layer NemoChonk GGUF with random weights for compare.sh."""
import os,struct,random,sys
R=random.Random(7)
E=3072;V=512;H=24;NX=32;F=4096;D=768;S=3;NH=16;KL=256;VL=256;IK=128
# kind per layer: (attn, ffn)
L=[tuple(x) for x in os.environ["LAYERS"].split(",")] if "LAYERS" in os.environ else [("s","d"),("g","m"),("g","m"),("s","m"),("g","n"),("g","d"),("g","m")]
T={"f32":(0,1,4,[]),"iq2_xxs":(16,256,66,[0]),"iq2_xs":(17,256,74,[0]),"iq3_xxs":(18,256,98,[0]),"iq3_s":(21,256,110,[0]),"iq2_s":(22,256,82,[0]),"iq4_xs":(23,256,136,[0]),"iq1_m":(29,256,56,[]),"q8_0":(8,32,34,[0]),"q4_k":(12,256,144,[0,2]),"bf16":(30,1,2,None)}
ts=[]
def f16(lo,hi):
    return struct.pack("<e",R.uniform(lo,hi))
def q(name,dims,ty):
    t,el,sz,sc=T[ty];n=1
    for d in dims:n*=d
    nb=n//el;b=bytearray(R.randbytes(nb*sz))
    for i in range(nb):
        for s in sc: b[i*sz+s:i*sz+s+2]=f16(2e-4,8e-4)
        if ty=='iq1_m': b[i*56+55]=b[i*56+55]&15|16
    ts.append((name,dims,t,bytes(b)))
def f(name,dims,lo,hi,ty="f32"):
    n=1
    for d in dims:n*=d
    if ty=="f32": b=b"".join(struct.pack("<f",R.uniform(lo,hi)) for _ in range(n))
    else: b=b"".join(struct.pack("<f",R.uniform(lo,hi))[2:] for _ in range(n))
    ts.append((name,dims,T[ty][0],b))
Q=["iq4_xs","iq3_s","iq2_s","iq3_xxs","q4_k","iq2_xs"]
def qt():return R.choice(Q)
f("token_embd.weight",[E,V],-1,1); f("output_norm.weight",[E],.5,1.5); f("hc_head_read.weight",[S],-1,1); q("output.weight",[E,V],"iq4_xs")
for i,(a,m) in enumerate(L):
    p=f"blk.{i}."
    f(p+"attn_norm.weight",[E],.5,1.5);f(p+"hc_attn_read.weight",[S],-1,1);f(p+"hc_attn_write.weight",[S],-1,1);f(p+"hc_attn_mix.weight",[S,S],-.7,.7)
    if a=="g":
        d=128;vv=64*H;hh=d*H
        q(p+"attn_q.weight",[E,hh],qt());q(p+"attn_k.weight",[E,hh*3],qt());q(p+"attn_v.weight",[E,vv*3],qt());q(p+"attn_output.weight",[vv,E],qt());q(p+"attn_gate.weight",[E,vv],qt())
        f(p+"ssm_conv1d.weight",[4,hh+3*(hh+vv)],-1,1);q(p+"ssm_alpha.weight",[E,H],"iq4_xs");q(p+"ssm_beta.weight",[E,3*H],"iq4_xs")
        f(p+"ssm_a.weight",[H],-1.5,-.02);f(p+"ssm_dt.bias",[H],-1,1);f(p+"ssm_norm.weight",[vv],.5,1.5)
    else:
        q(p+"attn_q.weight",[E,NH*KL],qt());q(p+"attn_k.weight",[E,KL],qt());q(p+"attn_v.weight",[E,VL],qt());q(p+"attn_output.weight",[NH*VL,E],qt())
        f(p+"indexer.q_norm.weight",[E],.5,1.5);f(p+"indexer.q_norm.bias",[E],-.1,.1);f(p+"indexer.k_norm.weight",[IK],.5,1.5);f(p+"indexer.k_norm.bias",[IK],-.1,.1)
        q(p+"indexer.attn_q_b.weight",[E,IK*4],qt());q(p+"indexer.attn_k.weight",[E,IK],qt());f(p+"indexer.proj.weight",[E,4],-.05,.05)
    if m=="n":continue
    f(p+"ffn_norm.weight",[E],.5,1.5);f(p+"hc_ffn_read.weight",[S],-1,1);f(p+"hc_ffn_write.weight",[S],-1,1);f(p+"hc_ffn_mix.weight",[S,S],-.7,.7)
    if m=="d": q(p+"ffn_up.weight",[E,6144],qt());q(p+"ffn_down.weight",[6144,E],qt())
    else:
        f(p+"hc_moe_read.weight",[S],-1,1);f(p+"ffn_pre_exp_norm.weight",[E],.5,1.5)
        f(p+"ffn_gate_inp.weight",[E,NX],-.02,.02,"bf16" if i==2 else "f32");f(p+"exp_probs_b.bias",[NX],-.1,.1)
        q(p+"ffn_latent_down.weight",[E,D],qt());q(p+"ffn_latent_up.weight",[D,E],qt());f(p+"ffn_routed_norm.weight",[D],.5,1.5)
        u,dn=[("iq2_xxs","iq3_s"),("iq2_xs","iq1_m"),("iq3_xxs","iq2_s"),("iq1_m","iq2_xxs")][i%4]
        q(p+"ffn_up_exps.weight",[D,F,NX],u);q(p+"ffn_down_exps.weight",[F,D,NX],dn)
        q(p+"ffn_up_shexp.weight",[E,F],qt());q(p+"ffn_down_shexp.weight",[F,E],qt())
def s(x):x=x.encode();return struct.pack("<Q",len(x))+x
kv=[]
def U(k,v):kv.append(s(k)+struct.pack("<II",4,v))
def FL(k,v):kv.append(s(k)+struct.pack("<If",6,v))
def ST(k,v):kv.append(s(k)+struct.pack("<I",8)+s(v))
def AR(k,v):kv.append(s(k)+struct.pack("<IIQ",9,4,len(v))+b"".join(struct.pack("<I",x) for x in v))
n="nemochonk."
ST("general.architecture","nemochonk")
for k,v in {"block_count":len(L),"embedding_length":E,"context_length":65536,"attention.head_count":NH,"attention.key_length":KL,"attention.value_length":VL,"expert_count":NX,"expert_used_count":10,"expert_shared_count":1,"moe_latent_size":D,"attention.indexer.head_count":4,"attention.indexer.key_length":IK,"attention.indexer.top_k":2048,"ssm.group_count":H,"ssm.state_size":128,"ssm.inner_size":64*H,"ssm.conv_kernel":4,"ssm.time_step_rank":H,"hyper_connection.count":3,"expert_gating_func":2,"vocab_size":V}.items():U(n+k,v)
AR(n+"attention.head_count_kv",[int(a=="s") for a,_ in L]);AR(n+"feed_forward_length",[6144*(m=="d") for _,m in L]);AR(n+"expert_feed_forward_length",[F*(m=="m") for _,m in L])
ST(n+"router_bias_space","score");kv.append(s(n+"expert_weights_norm")+struct.pack("<IB",7,1))
FL(n+"attention.layer_norm_rms_epsilon",1e-6);FL(n+"attention.layer_norm_epsilon",1e-5);FL(n+"expert_weights_scale",3.16);FL(n+"ssm.decay_min",.001)
o=open(sys.argv[1],"wb");h=b"GGUF"+struct.pack("<IQQ",3,len(ts),len(kv))+b"".join(kv);off=0
for nm,d,t,b in ts:
    h+=s(nm)+struct.pack("<I",len(d))+b"".join(struct.pack("<Q",x) for x in d)+struct.pack("<IQ",t,off);off+=(len(b)+31)&~31
h+=b"\0"*(-len(h)%32);o.write(h)
for _,_,_,b in ts:o.write(b+b"\0"*(-len(b)%32))
print(off/1e6,"MB")
