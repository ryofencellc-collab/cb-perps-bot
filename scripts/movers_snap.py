import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from snap_real import *
F24=[t for t in open("/tmp/fresh24.txt").read().split() if os.path.exists(f"{R}/mkt/{t}ususd_m1_2024.csv.gz")]
for t in F24: GR[t]=grid(t+"ususd")
if __name__=="__main__":
    P,q=basket(F24); rep("M1 24 fresh, 5%",P); rep("M1 24 fresh, 4%",basket(F24,thx=.04)[0]); x=P["2023":]; print("per stock since 23 (bp, nights):",{t:(int(round(x[t].mean()*1e4)),int(x[t].count())) for t in sorted(x,key=lambda t:-x[t].count())})
    rep("all 37",basket(ALL+F24)[0])
