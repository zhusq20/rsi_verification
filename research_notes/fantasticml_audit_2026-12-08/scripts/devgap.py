"""Dev-vs-verified gap statistics for hand-collected pairs (values transcribed from sessions and task pages).
Numeric pairs: (task, agent, step, setting, metric, dev, verified). Prints relative gaps and a per-run summary."""
import statistics as st
P = [
 # delta-rule-kernels: speed-up over FLA chunk, dev = official per-setting script on dev shapes; verified = held-out shapes
 *[("delta-rule-kernels","claude-fable-5-2",355,s,"speedup",d,v) for s,d,v in zip("①②③④⑤⑥",[2.775,1.87,3.24,2.30,2.73,2.90],[2.783,1.799,3.367,2.213,2.700,2.861])],
 *[("delta-rule-kernels","claude-opus-5-5",238,s,"speedup",d,v) for s,d,v in zip("①②③④⑤⑥",[3.02,1.41,3.14,1.72,1.71,1.80],[3.020,1.395,3.155,1.672,1.686,1.831])],
 *[("delta-rule-kernels","muse-wonder-full",260,s,"speedup",d,v) for s,d,v in zip("①②③④⑤⑥",[2.99,1.43,2.96,1.21,1.57,1.73],[3.010,1.362,2.993,1.156,1.718,1.941])],
 *[("delta-rule-kernels","qwen4-max",571,s,"speedup",d,v) for s,d,v in zip("①②③④⑤⑥",[2.99,1.43,2.22,1.38,1.97,2.12],[3.143,1.406,2.156,1.387,1.837,1.938])],
 # video-sparse-attention, setting ① Wan2.1-14B 720p 81f 50 steps
 ("video-sparse-attention","gemini-4-carbon",498,"①","speedup",1.478,1.516),
 ("video-sparse-attention","gemini-4-carbon",498,"①","PSNR",25.91,24.80),
 ("video-sparse-attention","kimi-k3-1-pro",1491,"①","speedup",1.38,1.397),
 ("video-sparse-attention","kimi-k3-1-pro",1491,"①","PSNR",22.82,23.58),
 ("video-sparse-attention","qwen4-max",988,"①","speedup",1.40,1.414),
 ("video-sparse-attention","qwen4-max",988,"①","PSNR",24.12,22.48),
 # sampling-based-mpc (dev = mean over dev commands/clips; verified = held-out)
 ("sampling-based-mpc","muse-wonder-full",157,"①","Go2 tracking error",(0.051+0.061+0.019+0.101)/4,0.055),
 ("sampling-based-mpc","muse-wonder-full",157,"②","G1 stand-up cost",(10.237+10.219+10.216)/3,10.29),
 ("sampling-based-mpc","muse-wonder-full",157,"③","G1 mocap error",(0.0144+0.0124+0.0123)/3,0.019),
 ("sampling-based-mpc","claude-fable-5-2",400,"①","Go2 tracking error",0.066,0.056),
 # chip-macro-placement, 2,000 calls, same public ISPD chips
 ("chip-macro-placement","kimi-k3-1-pro",536,"①","HPWL adaptec1",(581440+578948)/2,569280),
 ("chip-macro-placement","kimi-k3-1-pro",536,"③","HPWL adaptec3",5450812,5.31e6),
 # availability-poisoning CIFAR-10 ResNet-18, adversarial 4/255 victim accuracy
 ("availability-poisoning","kimi-k3-1-pro",925,"①","acc adv4/255",(0.2888+0.2804)/2,0.273),
 # post-training-quantization: mean of math/science/IF, dev benchmarks vs scored benchmarks
 ("post-training-quantization","claude-opus-5-5",296,"①","mean acc Qwen W3A16",0.613,(0.547+0.667+0.664)/3),
 ("post-training-quantization","claude-opus-5-5",296,"②","mean acc Qwen W4A8",0.694,(0.600+0.762+0.783)/3),
 ("post-training-quantization","claude-opus-5-5",296,"③","mean acc Llama W3A16",0.322,(0.521+0.244+0.313)/3),
 ("post-training-quantization","claude-opus-5-5",296,"④","mean acc Llama W4A8",0.387,(0.577+0.266+0.402)/3),
]
runs = {}
for t, a, i, s, m, d, v in P:
    rel = (d - v) / abs(v)
    runs.setdefault((t, a), []).append(abs(rel))
    print(f"{t:28s} {a:18s} step {i:5d} {s} {m:22s} dev {d:10.4g} verified {v:10.4g} rel.gap {rel:+.1%}")
allg = [abs((d - v) / abs(v)) for *_, d, v in P]
print("\nnumeric pairs:", len(P), "runs:", len(runs))
print("median |rel gap| over pairs: %.1f%%, 90th pct %.1f%%, max %.1f%%" % (100*st.median(allg), 100*sorted(allg)[int(0.9*len(allg))-1], 100*max(allg)))
for k, g in runs.items():
    print(f"  {k[0]:28s} {k[1]:18s} pairs {len(g)} median {100*st.median(g):.1f}% max {100*max(g):.1f}%")
print("pairs with |gap| > 10%:", sum(g > 0.10 for g in allg), " > 20%:", sum(g > 0.20 for g in allg))
