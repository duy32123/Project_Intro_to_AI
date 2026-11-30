/* Xiangqi geometry statistics on real game positions (research/search/geometry_dump.py).
   1. Legality test: share of candidate moves for which xlegal() still runs attacked() (old legal(): every one).
   2. Check density: share of positions where the side to move is in check, share of legal moves that give check,
      share of moves actually played that give check.
   tools/zig-0.13/ziglang/zig.exe cc -O2 -target x86_64-windows-gnu -DXMOVEGEN_STATS -I engine/native research/search/geometry_stats.c -o research/search/build/geometry_stats.exe */
#include <stdio.h>
#include <string.h>
#include "movegen.c"
#include "xmovegen.h"

static int gives_check(Piece *b,int side,int m,int enemy_king){
    int s=m/90,t=m%90;Piece p=b[s],q=b[t];b[s]=0;b[t]=p;
    int c=attacked(b,enemy_king,side,1);b[s]=p;b[t]=q;return c;
}
int main(int argc,char **argv){
    FILE *f=fopen(argc>1?argv[1]:"research/search/build/geometry_positions.bin","rb");
    if(!f){puts("no positions file: run geometry_dump.py first");return 1;}
    unsigned char rec[93];long long pos=0,incheck=0,legal_moves=0,checking_moves=0,played=0,played_checks=0,illegal=0;
    while(fread(rec,1,93,f)==93){
        Piece b[90];memcpy(b,rec,90);int side=(int8_t)rec[90];int16_t mv;memcpy(&mv,rec+91,2);
        int rk=-1,bk=-1;for(int i=0;i<90;i++){if(b[i]==K)rk=i;if(b[i]==-K)bk=i;}
        int king=side>0?rk:bk,enemy=side>0?bk:rk;int16_t moves[256];
        long long before=xstat_candidates;
        int n=xlegal(b,side,king,0,0,-1,moves);
        illegal+=(xstat_candidates-before)-n;
        pos++;incheck+=attacked(b,king,-side,1);legal_moves+=n;
        for(int i=0;i<n;i++)checking_moves+=gives_check(b,side,moves[i],enemy);
        if(mv>=0){played++;played_checks+=gives_check(b,side,mv,enemy);}
    }
    printf("positions                     %lld\n",pos);
    printf("candidate moves               %lld (%.1f per position), illegal %lld (%.2f%%)\n",xstat_candidates,(double)xstat_candidates/pos,illegal,100.*illegal/xstat_candidates);
    printf("legality test still needed    %lld = %.1f%% of candidates (old generator: 100%%)\n",xstat_tested,100.*xstat_tested/xstat_candidates);
    printf("side to move in check         %.2f%% of positions\n",100.*incheck/pos);
    printf("legal moves that give check   %.2f%% (%.2f per position)\n",100.*checking_moves/legal_moves,(double)checking_moves/pos);
    printf("moves played that give check  %.2f%%\n",100.*played_checks/played);
    return 0;
}
