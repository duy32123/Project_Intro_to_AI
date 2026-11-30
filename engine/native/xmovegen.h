/* Faster legal move generator for xtree.c only (movegen.c and the demo DLLs stay untouched).
   xlegal() returns exactly the moves legal() returns, in the same order, so every search is unchanged node for node.
   Two savings:
   1. The "does this leave my king attacked?" test is skipped when it cannot fail. If the side to move is not in
      check, a move by a piece other than the king can only expose the king by (a) vacating a square on the king's
      rank or file (rook, cannon screen, facing kings), (b) occupying a square on that rank or file (a new cannon
      screen), or (c) vacating a square diagonally next to the king (horse leg or elephant eye). Pawns and advisors
      attack regardless of other pieces. Every other move is legal without the test.
   2. caps = 1 generates captures only (quiescence), in the same relative order as the full list.
   checked: 1 / 0 if the caller knows whether the side to move is in check, -1 to compute it here. */

#ifdef XMOVEGEN_STATS   /* research/search/geometry_stats.c: how often the legality test is still needed */
static long long xstat_candidates, xstat_tested;
#define XSTAT(x) x
#else
#define XSTAT(x)
#endif

typedef struct {Piece *b; int side,king,kx,ky,first,count,caps,checked; int16_t *out;} XGen;

static int xcandidate(XGen *g,int s,int t){
    if(t<0) return 0;
    int p=g->b[s],q=g->b[t];
    if(q*g->side>0 || absval(q)==K) return 0;
    if(g->caps && !q) return 0;
    XSTAT(xstat_candidates++);
    int sx=s%9,sy=s/9,tx=t%9,ty=t/9;
    int risky=g->checked || absval(p)==K || sx==g->kx || sy==g->ky || tx==g->kx || ty==g->ky
              || (absval(sx-g->kx)==1 && absval(sy-g->ky)==1);
    if(risky){
        XSTAT(xstat_tested++);
        g->b[s]=0;g->b[t]=p;
        int ok=!attacked(g->b,absval(p)==K?t:g->king,-g->side,1);
        g->b[s]=p;g->b[t]=q;
        if(!ok) return 0;
    }
    g->out[g->count++]=(int16_t)(s*90+t);
    return g->first;
}

static int xlegal(Piece *b,int side,int king,int first,int caps,int checked,int16_t *out){
    if(checked<0) checked=attacked(b,king,-side,1);
    XGen g={b,side,king,king%9,king/9,first,0,caps,checked,out};
    for(int s=0;s<90;s++){
        int p=b[s]*side;
        if(p<=0) continue;
        int x=s%9,y=s/9;
        if(p==R || p==C){
            for(int j=0;j<4;j++){
                int screen=0;
                for(int k=1;;k++){
                    int t=sq(x+k*dx[j],y+k*dy[j]);
                    if(t<0) break;
                    if(!b[t]){if(!screen && xcandidate(&g,s,t)) return g.count;}
                    else if(p==C && !screen) screen=1;
                    else {if(xcandidate(&g,s,t)) return g.count;break;}
                }
            }
        } else if(p==P){
            if(xcandidate(&g,s,sq(x,y-side))) return g.count;
            if(crossed(y,side) && (xcandidate(&g,s,sq(x+1,y)) || xcandidate(&g,s,sq(x-1,y)))) return g.count;
        } else if(p==N){
            for(int a=-2;a<=2;a++) for(int d=-2;d<=2;d++){
                if(!a || !d || absval(a)+absval(d)!=3) continue;
                int t=sq(x+a,y+d);
                if(t>=0 && !b[sq(x+a/2,y+d/2)] && xcandidate(&g,s,t)) return g.count;
            }
        } else if(p==B || p==A){
            int jump=p==B?2:1;
            for(int a=-jump;a<=jump;a+=2*jump) for(int d=-jump;d<=jump;d+=2*jump){
                int t=sq(x+a,y+d);
                if(t<0) continue;
                if(p==B && (crossed(y+d,side) || b[sq(x+a/2,y+d/2)])) continue;
                if(p==A && !palace(x+a,y+d,side)) continue;
                if(xcandidate(&g,s,t)) return g.count;
            }
        } else if(p==K){
            static const int kx[4]={1,-1,0,0},ky[4]={0,0,1,-1};
            for(int j=0;j<4;j++)
                if(palace(x+kx[j],y+ky[j],side) && xcandidate(&g,s,sq(x+kx[j],y+ky[j]))) return g.count;
        }
    }
    return g.count;
}
