"""Broad fund universe (runs on GitHub Actions). Chosen by category and age, not by 2026 results."""
import os, yfinance as yf, pandas as pd
U=("SPY QQQ IWM DIA MDY RSP EFA EEM VGK EWJ EWG EWU EWQ EWI EWP EWL EWA EWC EWZ EWW EWY EWT EWH EWS EWM THD TUR EZA EPI FXI KWEB ASHR ILF VNM EIDO ARGT "
"XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE XLC SMH SOXX IGV HACK CIBR SKYY FDN IBB XBI IHI ITA XAR KRE KBE KIE ITB XHB XRT IYT JETS XOP OIH AMLP GDX GDXJ SIL COPX REMX LIT URA TAN ICLN PBW PHO MOO WOOD XME SLX ARKK BOTZ BLOK MJ VNQ MTUM VLUE QUAL USMV SPHB SPLV "
"GLD SLV PPLT PALL USO BNO UNG DBA DBB DBC CORN WEAT SOYB CPER CANE TLT IEF SHY TIP LQD HYG EMB MUB BND UUP FXE FXY FXB FXA FXC BITO DBMF KMLM CTA").split()
L=("SSO SDS UPRO SPXU QLD QID TQQQ SQQQ TNA TZA SOXL SOXS TECL TECS FAS FAZ ERX ERY LABU LABD NUGT DUST UCO SCO BOIL KOLD UGL GLL AGQ ZSL TMF TMV YINN YANG EDC EDZ CURE DRN DRV NAIL DPST UTSL DFEN WEBL WEBS HIBL HIBS GUSH DRIP FNGU MIDU KORU BITX BITI SVXY VIXY UVXY").split()
os.makedirs("out",exist_ok=True); 
for nm,l in (("wide",U),("lev",L)):
    C={}
    for t in l:
        for a in range(3):
            try:
                d=yf.download(t,start="2005-01-01",auto_adjust=False,progress=False,multi_level_index=False)
                if len(d): C[t]=d["Adj Close"]; break
            except Exception as e: print(t,e)
        if t not in C: print("MISSING",t)
    x=pd.DataFrame(C); x.to_csv(f"out/{nm}.csv.gz"); print(nm,x.shape,x.index[-1])
