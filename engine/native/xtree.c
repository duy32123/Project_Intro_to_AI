/* XTREE: experimental single search source for N and eval32 students (copy of tree_eval32.c).
   flags==0 and max_nodes==0 must reproduce tree.c (evaluator 0) and tree_eval32.c exactly; see research/search/bench.py.
   Native negamax + PVS; no imported engine search/evaluation code.
   All game keys, piece scores and historical occurrences arrive from XiangqiLab.
   Feature flags (bitmask):
     XF_KEEP_TT (1) = N1a: the transposition table lives in a caller-owned Keep handle and survives between moves.
       Entries from earlier searches only supply the hash move; bound cut-offs still require an entry written by
       the current search (same generation), so scores never cross searches. With a fresh handle the search is
       identical to flags==0.
     XF_TT_SCORES (2) = N1b: bound cut-offs may use entries from earlier searches (any generation). Safe because the
       entry must match key, history context (ctx: repetition-relevant history) and ABSOLUTE game ply (240-ply rule),
       and mate scores are stored relative to the node. Needs XF_KEEP_TT to have any effect across moves.
     XF_TT_DEEPER (4) = N1b: an entry searched deeper than requested may also cut (depth >= d instead of depth == d).
     XF_NULL (8) = null-move pruning: at d >= 3, not in check, not right after a null move, |beta| below mate scores,
       static eval >= beta and the side to move still has a rook, horse or cannon. The side passes (key ^= turn) and a
       zero-window search at depth d-1-R (R = 2, 3 from d >= 6) that fails high returns beta. A null move starts a new
       repetition window, like a capture.
     XF_LMR (16) = late move reductions on the PVS zero-window search: move index >= 3, d >= 3, quiet, not a killer,
       not in check and not giving check. r = floor(0.5 + ln(d) ln(i+1) / 2), at most d-2; a reduced search that
       beats alpha is repeated at full depth before the usual PVS re-search.
     XF_LMR_NOPV (64) = with XF_LMR or XF_LMR_SOFT: reduce only in non-PV nodes (beta - alpha == 1), as most engines do.
     Evaluator 3 = XNET perspective NNUE (xnet.h, research/nnue): the network pointer is an XNet, the static eval is
       the net output for the side to move (no handwritten term); width XNET_H and buckets XNET_B are compile-time.
     XF_LMR_SOFT (32) = gentler LMR (used instead of XF_LMR's table when set): move index >= 5 and
       r = floor(0.5 + ln(d) ln(i+1) / 3).
     XF_CHECKEXT (128) = check extension: a node whose side to move is in check is searched one ply deeper (also at
       d == 0, before quiescence), only while ply + d < MAX_PLY - 8 so the stack stays bounded.
     XF_RFP (256) = reverse futility pruning: non-PV node (beta - alpha == 1), ply > 0, d <= RFP_DEPTH, not in check,
       |beta| below mate scores and static eval - margin * d >= beta: return the static eval. margin defaults to
       RFP_MARGIN and can be changed per process with xset_rfp_margin (one engine process = one player).
     XF_ASP (512) = aspiration windows at the root from d >= 4: window +-ASP_DELTA around the previous iteration's
       score; a fail low or fail high widens that side (delta doubles) and searches again.
     XF_CHECKEXT_PV (2048) / XF_CHECKEXT_DEEP (4096) = lighter check extensions (ignored when XF_CHECKEXT is set):
       a node in check at ply > 0 is searched one ply deeper only when d >= 1 (never at the horizon: quiescence
       already searches every evasion), only while the path holds fewer than root_depth / CHECKEXT_LITE_DIV
       extensions, and only in a PV node (beta - alpha > 1, flag 2048) or with d >= 3 (flag 4096); with both flags
       either condition suffices.
     XF_LMP (8192) = late move pruning: non-PV node, ply > 0, not in check, d <= PRUNE_DEPTH: a quiet move (no capture,
       not a killer, not giving check) at list index >= 3 + d*d is skipped. The first move is always searched.
     XF_FUT (16384) = futility pruning: same nodes, alpha not a mate score, static eval + FUT_BASE + FUT_PER_DEPTH * d
       <= alpha: every quiet move after the first is skipped (same quiet definition).
     XF_QSEE (32768) = quiescence (not in check) skips captures whose static exchange evaluation is negative. see() plays
       the exchange on the target square, each side recapturing with its cheapest attacker; the board is updated after
       every capture, so cannon screens, horse legs and elephant eyes that open or close are handled. Pins are ignored.
     XF_TM (1024) = time management helper: the cancel callback may return 2 ("soft limit passed"), which never aborts
       a running iteration but stops the next one from starting. Return value 1 still aborts at once. The limits
       themselves are set by the caller (research/search/xuci.py).
   Entry.ply holds the absolute ply root_ply+ply; mate scores are stored node-relative. Within one search both are
   exact re-encodings, so flags==0 is unchanged. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "movegen.c"
#include "xmovegen.h"
#include "eval32.h"
#include "xnet.h"

#define MAX_PLY 96
#define CAP 8100
#define TT_SIZE 65536
#define INF 200000
#define MATE_SCORE 100000
#define XF_KEEP_TT 1
#define XF_TT_SCORES 2
#define XF_TT_DEEPER 4
#define XF_NULL 8
#define XF_LMR 16
#define XF_LMR_SOFT 32
#define XF_LMR_NOPV 64
#define XF_CHECKEXT 128
#define XF_RFP 256
#define XF_ASP 512
#define XF_TM 1024
#define XF_CHECKEXT_PV 2048
#define XF_CHECKEXT_DEEP 4096
#define XF_LMP 8192
#define XF_FUT 16384
#define XF_QSEE 32768
#ifndef PRUNE_DEPTH
#define PRUNE_DEPTH 3
#endif
#ifndef FUT_BASE
#define FUT_BASE 100
#endif
#ifndef FUT_PER_DEPTH
#define FUT_PER_DEPTH 100
#endif
#ifndef RFP_DEPTH
#define RFP_DEPTH 6
#endif
#ifndef RFP_MARGIN
#define RFP_MARGIN 120
#endif
#ifndef CHECKEXT_LITE_DIV
#define CHECKEXT_LITE_DIV 2
#endif
#ifndef ASP_DELTA
#define ASP_DELTA 40
#endif
#define MATE_BOUND (MATE_SCORE-1000)
static int rfp_margin=RFP_MARGIN;

typedef int (*Cancel)(void);
typedef struct {
    uint64_t key,context;
    int score,depth,ply,move,flag;
    uint32_t gen;
} Entry;
typedef struct {
    Entry *tt;
    uint32_t gen;
} Keep;
typedef struct {
    int16_t moves[CAP];
    int priority[CAP];
} Frame;
typedef struct {
    Piece b[90];
    const Eval32Net *network;
    int evaluator,acc[2][32];
    const XNet *xnet;
    int16_t xacc[2][XNET_H];
    int kings[2],side,score,root_ply;
    uint64_t key,ctx,previous[420];
    int previous_len,start_index;
    const int *pst;
    const double *table;
    const uint64_t *z;
    uint64_t turn;
    int history[2][8100],killer[MAX_PLY][2],root_pick;
    uint64_t nodes;
    int aborted,play,with_bounds,flags;
    int no_null[MAX_PLY];
    int exts[MAX_PLY],root_depth;   /* XF_CHECKEXT_PV/DEEP: extensions used on the path to ply; current iteration */
    uint64_t max_nodes;
    uint32_t gen;
    Entry *tt;
    Frame *stack;
    Cancel cancel;
} Tree;
typedef struct {
    int victim;
    uint64_t ctx,key;
    int start,score;
} Undo;
static const int piecevalue[8]={0,100,405,205,910,440,205,10000};

/* Cheapest piece of side `by` attacking square t (-1 if none); same geometry as attacked() in movegen.c. */
static int least_attacker(const Piece *b,int t,int by){
    int x=t%9,y=t/9,u;
    if((u=sq(x,y+by))>=0 && b[u]==by*P) return u;
    if(crossed(y,by)){
        if((u=sq(x-1,y))>=0 && b[u]==by*P) return u;
        if((u=sq(x+1,y))>=0 && b[u]==by*P) return u;
    }
    for(int a=-1;a<=1;a+=2) for(int d=-1;d<=1;d+=2){
        if(palace(x,y,by) && (u=sq(x+a,y+d))>=0 && b[u]==by*A) return u;
        if(!crossed(y,by) && (u=sq(x+2*a,y+2*d))>=0 && b[u]==by*B && !b[sq(x+a,y+d)]) return u;
    }
    for(int j=0;j<8;j++){
        int sx=x-hx[j],sy=y-hy[j];
        if((u=sq(sx,sy))>=0 && b[u]==by*N && !b[sq(sx+hx[j]/2,sy+hy[j]/2)]) return u;
    }
    int rook=-1,cannon=-1,king=-1;
    for(int i=0;i<4;i++){
        int screen=0;
        for(int k=1;;k++){
            int v=sq(x+k*dx[i],y+k*dy[i]);
            if(v<0) break;
            if(!b[v]) continue;
            if(!screen){
                if(b[v]==by*R) rook=v;
                else if(b[v]==by*K && k==1 && palace(x,y,by)) king=v;
                screen=1;
            }else{
                if(b[v]==by*C) cannon=v;
                break;
            }
        }
    }
    return cannon>=0?cannon:rook>=0?rook:king;
}

/* Static exchange evaluation of capture m for the side to move (material, centipawns). */
static int see(const Piece *board,int m){
    Piece b[90];memcpy(b,board,sizeof b);
    int s=m/90,to=m%90,gain[40],d=0,by=b[s]>0?-1:1;
    gain[0]=piecevalue[absval(b[to])];
    b[to]=b[s];b[s]=0;
    while(d<39){
        int u=least_attacker(b,to,by);
        if(u<0) break;
        d++;gain[d]=piecevalue[absval(b[to])]-gain[d-1];
        if((-gain[d-1]>gain[d]?-gain[d-1]:gain[d])<0) break;   /* neither side can gain by continuing */
        b[to]=b[u];b[u]=0;by=-by;
    }
    for(;d>0;d--) gain[d-1]=-(-gain[d-1]>gain[d]?-gain[d-1]:gain[d]);   /* each side may stop instead of recapturing */
    return gain[0];
}
static uint64_t mix(uint64_t x){
    x^=x>>30; x*=UINT64_C(0xbf58476d1ce4e5b9);
    x^=x>>27; x*=UINT64_C(0x94d049bb133111eb); return x^(x>>31);
}
static void push(Tree *t,int move,Undo *u){
    int a=move/90,b=move%90,p=t->b[a],q=t->b[b];
    u->victim=q;u->score=t->score;u->key=t->key;u->ctx=t->ctx;u->start=t->start_index;
    int off=(p+7)*90;
    t->score+=t->pst[off+b]-t->pst[off+a];
    t->key^=t->z[off+b]^t->z[off+a]^t->turn;
    if(q){t->score-=t->pst[(q+7)*90+b];t->key^=t->z[(q+7)*90+b];}
    if(t->evaluator==2){
        eval32_update(t->acc,t->network,p,a,-1);
        eval32_update(t->acc,t->network,p,b,1);
        if(q)eval32_update(t->acc,t->network,q,b,-1);
    }
    else if(t->evaluator==3){
        xnet_update(t->xacc,t->xnet,p,a,-1);
        xnet_update(t->xacc,t->xnet,p,b,1);
        if(q)xnet_update(t->xacc,t->xnet,q,b,-1);
    }
    t->b[b]=p;t->b[a]=0;
    if(absval(p)==K)t->kings[t->side>0]=b;
    if(q || (absval(p)==P && a/9!=b/9)){t->ctx=0;t->start_index=t->previous_len;}
    t->ctx+=mix(t->key);
    t->previous[t->previous_len++]=t->key;
    t->side=-t->side;
}
static void pop(Tree *t,int m,const Undo *u){
    int a=m/90,b=m%90,p=t->b[b];
    if(t->evaluator==2){
        eval32_update(t->acc,t->network,p,b,-1);
        eval32_update(t->acc,t->network,p,a,1);
        if(u->victim)eval32_update(t->acc,t->network,u->victim,b,1);
    }
    else if(t->evaluator==3){
        xnet_update(t->xacc,t->xnet,p,b,-1);
        xnet_update(t->xacc,t->xnet,p,a,1);
        if(u->victim)xnet_update(t->xacc,t->xnet,u->victim,b,1);
    }
    t->side=-t->side;t->b[a]=p;t->b[b]=u->victim;
    if(absval(p)==K)t->kings[t->side>0]=a;
    t->score=u->score;t->key=u->key;t->ctx=u->ctx;t->start_index=u->start;t->previous_len--;
}
typedef struct {uint64_t key,ctx;int start;} NullUndo;
static void push_null(Tree *t,NullUndo *u){
    u->key=t->key;u->ctx=t->ctx;u->start=t->start_index;
    t->key^=t->turn;t->ctx=0;t->start_index=t->previous_len;
    t->ctx+=mix(t->key);t->previous[t->previous_len++]=t->key;t->side=-t->side;
}
static void pop_null(Tree *t,const NullUndo *u){
    t->side=-t->side;t->key=u->key;t->ctx=u->ctx;t->start_index=u->start;t->previous_len--;
}
static int has_pieces(const Tree *t){
    for(int s=0;s<90;s++){int p=t->b[s];if(p && (p>0)==(t->side>0)){p=absval(p);if(p==R||p==N||p==C)return 1;}}
    return 0;
}
static int lmr_table[2][64][128];
static void lmr_init(void){
    if(lmr_table[0][63][127])return;
    for(int d=1;d<64;d++)for(int i=1;i<128;i++){
        lmr_table[0][d][i]=(int)(0.5+log(d)*log(i+1)/2.0);
        lmr_table[1][d][i]=i>=5?(int)(0.5+log(d)*log(i+1)/3.0):0;
    }
}
static int draw(const Tree *t,int ply){
    if(t->root_ply+ply>=240)return 1;
    int count=0;
    for(int i=t->start_index;i<t->previous_len;i++)
        if(t->previous[i]==t->key && ++count==3)return 1;
    return 0;
}
static int stopped(Tree *t){
    t->nodes++;
    if(t->max_nodes && t->nodes>t->max_nodes)t->aborted=1;
    else if((t->nodes&255)==1 && t->cancel()==1)t->aborted=1;
    return t->aborted;
}
static void order(Tree *t,Frame *f,int n,int ply,int hashmove,int table_mode){
    for(int i=0;i<n;i++){
        int m=f->moves[i],s=m/90,d=m%90,p=t->b[s],q=t->b[d];
        int rank=table_mode?0:t->history[t->side>0][m];
        if(m==hashmove)rank=2000000;
        else if(q)rank=1800000+16*piecevalue[absval(q)]-piecevalue[absval(p)];
        else if(t->killer[ply][0]==m)rank=1600001;
        else if(t->killer[ply][1]==m)rank=1600000;
        int j=i;
        while(j>0 && rank>f->priority[j-1]){
            f->moves[j]=f->moves[j-1];f->priority[j]=f->priority[j-1];j--;
        }
        f->moves[j]=m;f->priority[j]=rank;
    }
}
/* Only enter after every higher-priority move failed to cut. */
static double table_score(Tree *t,int m){
    int s=m/90,d=m%90,p=absval(t->b[s])-1;
    if(t->side<0){s=(9-s/9)*9+s%9;d=(9-d/9)*9+d%9;}
    return t->table[p*8100+s*90+d];
}
static void order_remaining(Tree *t,Frame *f,int begin,int end){
    for(int i=begin+1;i<end;i++){
        int m=f->moves[i],j=i;
        double value=table_score(t,m);
        while(j>begin && value>table_score(t,f->moves[j-1])){
            f->moves[j]=f->moves[j-1];j--;
        }
        f->moves[j]=m;
    }
}
static int static_eval(const Tree *t){
    #ifdef EVAL32_VERIFY_ACC
    if(t->evaluator==2){
        int reference[2][32];eval32_rebuild(reference,t->network,t->b);
        if(memcmp(reference,t->acc,sizeof(reference)))abort();
    }
    #endif
    if(t->evaluator==3){
        #ifdef XNET_VERIFY_ACC
        int16_t reference[2][XNET_H];xnet_rebuild(reference,t->xnet,t->b);
        if(memcmp(reference,t->xacc,sizeof(reference)))abort();
        #endif
        return xnet_eval(t->xacc,t->xnet,t->side,XNET_B>1?xnet_bucket(t->b):0);
    }
    int red=t->evaluator ? t->score*5/8 : t->score;
    if(t->evaluator==2)red+=eval32_residual(t->acc,t->network);
    return t->side*red;
}
static int gives_check(Tree *t,int m){   /* would move m attack the opponent's king? (board only, restored) */
    int s=m/90,to=m%90;Piece p=t->b[s],q=t->b[to];
    t->b[s]=0;t->b[to]=p;
    int c=attacked(t->b,t->kings[t->side<0],t->side,1);
    t->b[s]=p;t->b[to]=q;
    return c;
}
static int quiet_search(Tree *t,int alpha,int beta,int ply,int left){
    if(stopped(t)||draw(t,ply))return 0;
    Frame *f=t->stack+ply;
    int king=t->kings[t->side>0],incheck=attacked(t->b,king,-t->side,1);
    if(!xlegal(t->b,t->side,king,1,0,incheck,f->moves))return -MATE_SCORE+ply;   /* any legal move at all? */
    int stand=static_eval(t);
    if(!left)return stand;
    int n;
    if(!incheck){
        if(stand>=beta)return stand;
        if(stand>alpha)alpha=stand;
        n=xlegal(t->b,t->side,king,0,1,0,f->moves);   /* captures only: same order as filtering the full list */
    }
    else n=xlegal(t->b,t->side,king,0,0,1,f->moves);
    order(t,f,n,ply,-1,0);
    for(int i=0;i<n;i++){
        int m=f->moves[i];
        if(!incheck && (t->flags&XF_QSEE) && see(t->b,m)<0) continue;
        Undo u;push(t,m,&u);
        int val=-quiet_search(t,-beta,-alpha,ply+1,left-1);
        pop(t,m,&u);
        if(t->aborted)return 0;
        if(val>=beta)return val;
        if(val>alpha)alpha=val;
    }
    return alpha;
}
static int to_tt(int s,int ply){return s>MATE_BOUND?s+ply:s<-MATE_BOUND?s-ply:s;}
static int from_tt(int s,int ply){return s>MATE_BOUND?s-ply:s<-MATE_BOUND?s+ply:s;}
static int search(Tree *t,int d,int alpha,int beta,int ply){
    if(stopped(t)||draw(t,ply))return 0;
    Frame *f=t->stack+ply;
    int checked=-1;   /* side to move in check: -1 = not computed yet */
    if((t->flags&XF_CHECKEXT) && ply && ply+d<MAX_PLY-8){
        checked=attacked(t->b,t->kings[t->side>0],-t->side,1);
        if(checked)d++;
    }
    else if(!(t->flags&XF_CHECKEXT) && (t->flags&(XF_CHECKEXT_PV|XF_CHECKEXT_DEEP)) && ply && d>0){
        t->exts[ply]=t->exts[ply-1];
        checked=attacked(t->b,t->kings[t->side>0],-t->side,1);
        int where=((t->flags&XF_CHECKEXT_PV) && beta-alpha>1) || ((t->flags&XF_CHECKEXT_DEEP) && d>=3);
        if(checked && where && CHECKEXT_LITE_DIV*t->exts[ply]<t->root_depth && ply+d<MAX_PLY-8){d++;t->exts[ply]++;}
    }
    if(!d){
        if(t->play)return quiet_search(t,alpha,beta,ply,3);
        return xlegal(t->b,t->side,t->kings[t->side>0],1,0,checked,f->moves)?static_eval(t):-MATE_SCORE+ply;
    }
    int orig=alpha,hashmove=-1;
    Entry *entry=t->tt+(t->key&(TT_SIZE-1));
    if(entry->flag && entry->key==t->key){
        hashmove=entry->move;
        int fresh=(t->flags&XF_TT_SCORES) || entry->gen==t->gen;
        int deep=(t->flags&XF_TT_DEEPER) ? entry->depth>=d : entry->depth==d;
        if(t->with_bounds && ply && fresh && entry->ply==t->root_ply+ply && deep && entry->context==t->ctx){
            int s=from_tt(entry->score,ply);
            if(entry->flag==1 || (entry->flag==2 && s>=beta) || (entry->flag==3 && s<=alpha))return s;
        }
    }
    if(checked<0)checked=attacked(t->b,t->kings[t->side>0],-t->side,1);
    int n=xlegal(t->b,t->side,t->kings[t->side>0],0,0,checked,f->moves);
    if(!n)return -MATE_SCORE+ply;
    int incheck=checked;   /* only read by flag-gated code (RFP, null move, LMR) */
    if((t->flags&XF_RFP) && ply && beta-alpha==1 && d<=RFP_DEPTH && !incheck && beta<MATE_BOUND && beta>-MATE_BOUND){
        int ev=static_eval(t);
        if(ev-rfp_margin*d>=beta)return ev;
    }
    if((t->flags&XF_NULL) && ply && d>=3 && !incheck && !t->no_null[ply] && beta<MATE_BOUND && beta>-MATE_BOUND
       && static_eval(t)>=beta && has_pieces(t)){
        int R=d>=6?3:2;NullUndo nu;push_null(t,&nu);
        t->no_null[ply+1]=1;
        int val=-search(t,d-1-R,-beta,-beta+1,ply+1);
        t->no_null[ply+1]=0;
        pop_null(t,&nu);
        if(t->aborted)return 0;
        if(val>=beta)return beta;
    }
    int pending=t->table && d>=2;
    order(t,f,n,ply,hashmove,pending);
    int prunable=(t->flags&(XF_LMP|XF_FUT)) && ply && beta-alpha==1 && !incheck && d<=PRUNE_DEPTH;
    int lmp=prunable && (t->flags&XF_LMP);
    int fut=prunable && (t->flags&XF_FUT) && alpha<MATE_BOUND && alpha>-MATE_BOUND && static_eval(t)+FUT_BASE+FUT_PER_DEPTH*d<=alpha;
    int best=-INF,choice=f->moves[0];
    for(int i=0;i<n;i++){
        if(pending && f->priority[i]==0){order_remaining(t,f,i,n);pending=0;}
        int m=f->moves[i];
        if(i && (fut || (lmp && i>=3+d*d)) && !t->b[m%90] && m!=t->killer[ply][0] && m!=t->killer[ply][1] && !gives_check(t,m))continue;
        Undo u;push(t,m,&u);
        int val;
        if(!i)val=-search(t,d-1,-beta,-alpha,ply+1);
        else{
            int r=0;
            if((t->flags&(XF_LMR|XF_LMR_SOFT)) && !((t->flags&XF_LMR_NOPV) && beta-alpha>1) && i>=3 && d>=3 && !u.victim && !incheck && m!=t->killer[ply][0] && m!=t->killer[ply][1]
               && !attacked(t->b,t->kings[t->side>0],-t->side,1)){
                r=lmr_table[(t->flags&XF_LMR_SOFT)?1:0][d<63?d:63][i<127?i:127];
                if(r>d-2)r=d-2;
            }
            val=-search(t,d-1-r,-alpha-1,-alpha,ply+1);
            if(r && !t->aborted && val>alpha)val=-search(t,d-1,-alpha-1,-alpha,ply+1);
            if(!t->aborted && val>alpha && val<beta)val=-search(t,d-1,-beta,-alpha,ply+1);
        }
        pop(t,m,&u);
        if(t->aborted)return 0;
        if(val>best){best=val;choice=m;}
        if(val>alpha)alpha=val;
        if(alpha>=beta){
            if(!u.victim){
                if(m!=t->killer[ply][0]){t->killer[ply][1]=t->killer[ply][0];t->killer[ply][0]=m;}
                int *h=&t->history[t->side>0][m];
                if(*h<1000000)*h+=d*d;
            }
            break;
        }
    }
    if(!ply)t->root_pick=choice;
    *entry=(Entry){t->key,t->ctx,to_tt(best,ply),d,t->root_ply+ply,choice,best<=orig?3:best>=beta?2:1,t->gen};
    return best;
}
EXPORT void xset_rfp_margin(int margin){rfp_margin=margin;}
EXPORT void *xkeep_new(void){
    Keep *k=calloc(1,sizeof(Keep));if(!k)return 0;
    k->tt=calloc(TT_SIZE,sizeof(Entry));if(!k->tt){free(k);return 0;}
    return k;
}
EXPORT void xkeep_clear(void *handle){
    Keep *k=handle;memset(k->tt,0,TT_SIZE*sizeof(Entry));k->gen=0;
}
EXPORT void xkeep_free(void *handle){
    Keep *k=handle;if(k){free(k->tt);free(k);}
}
EXPORT int xsearch(const Piece *board,int side,int redking,int blackking,int score,int gameply,
                    uint64_t key,uint64_t turn,const uint64_t *z,const int *pst,
                    const uint64_t *prior,int nprior,int depth,int play,int bounds,const double *table,Cancel cancel,
                    int *out,uint64_t *nodes,int evaluator,const Eval32Net *network,uint64_t max_nodes,int flags,void *keep){
    if(evaluator<0 || evaluator>3 || (evaluator>=2 && !network))return -2;
    if(nprior<1 || nprior>241 || depth<1 || depth>80)return -1;
    if((flags&XF_KEEP_TT) && !keep)return -3;
    Keep *k=(flags&XF_KEEP_TT)?keep:0;
    Tree *t=calloc(1,sizeof(Tree));if(!t)return -1;
    t->stack=calloc(MAX_PLY,sizeof(Frame));
    if(k){t->tt=k->tt;t->gen=++k->gen;}else t->tt=calloc(TT_SIZE,sizeof(Entry));
    if(!t->stack || !t->tt){free(t->stack);if(!k)free(t->tt);free(t);return -1;}
    memcpy(t->b,board,90);t->side=side;t->kings[0]=blackking;t->kings[1]=redking;
    t->evaluator=evaluator;t->network=network;
    if(evaluator==2)eval32_rebuild(t->acc,network,board);
    if(evaluator==3){t->xnet=(const XNet*)network;t->network=0;xnet_rebuild(t->xacc,t->xnet,board);}
    t->score=score;t->root_ply=gameply;t->key=key;t->turn=turn;t->z=z;t->pst=pst;
    memcpy(t->previous,prior,nprior*sizeof(uint64_t));t->previous_len=nprior;
    for(int i=0;i<nprior;i++)t->ctx+=mix(prior[i]);
    if(flags&(XF_LMR|XF_LMR_SOFT))lmr_init();
    t->cancel=cancel;t->table=table;t->play=play;t->with_bounds=bounds;t->max_nodes=max_nodes;t->flags=flags;
    out[0]=-1;out[1]=0;out[2]=0;
    if(!draw(t,0) && xlegal(t->b,side,t->kings[side>0],1,0,-1,t->stack[0].moves))out[0]=t->stack[0].moves[0];
    for(int d=1;d<=depth && out[0]>=0;d++){
        if((flags&XF_TM) && d>1 && t->cancel()==2)break;   /* soft limit: do not start another iteration */
        t->root_pick=-1;t->root_depth=d;
        int val;
        if((flags&XF_ASP) && d>=4 && out[1]>-MATE_BOUND && out[1]<MATE_BOUND){
            int delta=ASP_DELTA,lo=out[1]-delta,hi=out[1]+delta;
            for(;;){
                val=search(t,d,lo,hi,0);
                if(t->aborted)break;
                if(val<=lo){lo=lo-delta<=-MATE_BOUND?-INF:lo-delta;delta*=2;}
                else if(val>=hi){hi=hi+delta>=MATE_BOUND?INF:hi+delta;delta*=2;}
                else break;
                if(lo==-INF && hi==INF){val=search(t,d,-INF,INF,0);break;}
            }
        }
        else val=search(t,d,-INF,INF,0);
        if(t->aborted)break;
        out[0]=t->root_pick;out[1]=val;out[2]=d;
        if(play && val>=MATE_SCORE-d)break;
    }
    *nodes=t->nodes;free(t->stack);if(!k)free(t->tt);free(t);return 0;
}
/* XNET checks: static eval of a position (rebuild), and a trace of n pushes then n pops comparing the incremental
   accumulator with a rebuild at every step. out[k] = static eval (side to move) at step k (2n+1 values). */
EXPORT int xnet_static(const Piece *board,int side,const void *net,int bucket){
    int16_t acc[2][XNET_H];xnet_rebuild(acc,(const XNet*)net,board);
    return xnet_eval(acc,(const XNet*)net,side,bucket<0?(XNET_B>1?xnet_bucket(board):0):bucket);
}
EXPORT int xnet_trace(const Piece *board,int side,const void *net,const int *moves,int n,int *out){
    if(n<0 || n>160)return -1;
    Tree *t=calloc(1,sizeof(Tree));if(!t)return -2;
    static const uint64_t zero_z[1350]={0};static const int zero_pst[1350]={0};
    memcpy(t->b,board,90);t->side=side;t->z=zero_z;t->pst=zero_pst;t->evaluator=3;t->xnet=(const XNet*)net;
    for(int s=0;s<90;s++)if(absval(board[s])==K)t->kings[board[s]>0]=s;
    xnet_rebuild(t->xacc,t->xnet,board);
    Undo undo[160];int errors=0,k=0;int16_t ref[2][XNET_H];
    out[k++]=static_eval(t);
    for(int i=0;i<n;i++){
        push(t,moves[i],undo+i);xnet_rebuild(ref,t->xnet,t->b);errors+=memcmp(ref,t->xacc,sizeof(ref))!=0;out[k++]=static_eval(t);
    }
    for(int i=n-1;i>=0;i--){
        pop(t,moves[i],undo+i);xnet_rebuild(ref,t->xnet,t->b);errors+=memcmp(ref,t->xacc,sizeof(ref))!=0;out[k++]=static_eval(t);
    }
    free(t);return errors;
}
