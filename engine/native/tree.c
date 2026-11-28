/* Native negamax + PVS; no imported engine search/evaluation code.
   All game keys, piece scores and historical occurrences arrive from XiangqiLab. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "movegen.c"

#define MAX_PLY 96
#define CAP 8100
#define TT_SIZE 65536
#define INF 200000
#define MATE_SCORE 100000

typedef int (*Cancel)(void);
typedef struct {
    uint64_t key,context;
    int score,depth,ply,move,flag;
} Entry;
typedef struct {
    int16_t moves[CAP];
    int priority[CAP];
} Frame;
typedef struct {
    Piece b[90];
    int kings[2],side,score,root_ply;
    uint64_t key,ctx,previous[420];
    int previous_len,start_index;
    const int *pst;
    const double *table;
    const uint64_t *z;
    uint64_t turn;
    int history[2][8100],killer[MAX_PLY][2],root_pick;
    uint64_t nodes;
    int aborted,play,with_bounds;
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
    t->b[b]=p;t->b[a]=0;
    if(absval(p)==K)t->kings[t->side>0]=b;
    if(q || (absval(p)==P && a/9!=b/9)){t->ctx=0;t->start_index=t->previous_len;}
    t->ctx+=mix(t->key);
    t->previous[t->previous_len++]=t->key;
    t->side=-t->side;
}
static void pop(Tree *t,int m,const Undo *u){
    int a=m/90,b=m%90,p=t->b[b];
    t->side=-t->side;t->b[a]=p;t->b[b]=u->victim;
    if(absval(p)==K)t->kings[t->side>0]=a;
    t->score=u->score;t->key=u->key;t->ctx=u->ctx;t->start_index=u->start;t->previous_len--;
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
    if((t->nodes&255)==1 && t->cancel())t->aborted=1;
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
static int quiet_search(Tree *t,int alpha,int beta,int ply,int left){
    if(stopped(t)||draw(t,ply))return 0;
    Frame *f=t->stack+ply;
    int n=legal(t->b,t->side,t->kings[t->side>0],0,f->moves);
    if(!n)return -MATE_SCORE+ply;
    int stand=t->side*t->score;
    if(!left)return stand;
    if(!attacked(t->b,t->kings[t->side>0],-t->side,1)){
        if(stand>=beta)return stand;
        if(stand>alpha)alpha=stand;
        int k=0;
        for(int i=0;i<n;i++)if(t->b[f->moves[i]%90])f->moves[k++]=f->moves[i];
        n=k;
    }
    order(t,f,n,ply,-1,0);
    for(int i=0;i<n;i++){
        int m=f->moves[i];Undo u;push(t,m,&u);
        int val=-quiet_search(t,-beta,-alpha,ply+1,left-1);
        pop(t,m,&u);
        if(t->aborted)return 0;
        if(val>=beta)return val;
        if(val>alpha)alpha=val;
    }
    return alpha;
}
static int search(Tree *t,int d,int alpha,int beta,int ply){
    if(stopped(t)||draw(t,ply))return 0;
    Frame *f=t->stack+ply;
    if(!d){
        if(t->play)return quiet_search(t,alpha,beta,ply,3);
        return legal(t->b,t->side,t->kings[t->side>0],1,f->moves)?t->score*t->side:-MATE_SCORE+ply;
    }
    int orig=alpha,hashmove=-1;
    Entry *entry=t->tt+(t->key&(TT_SIZE-1));
    if(entry->flag && entry->key==t->key){
        hashmove=entry->move;
        if(t->with_bounds && ply && entry->ply==ply && entry->depth==d && entry->context==t->ctx){
            if(entry->flag==1 || (entry->flag==2 && entry->score>=beta) || (entry->flag==3 && entry->score<=alpha))return entry->score;
        }
    }
    int n=legal(t->b,t->side,t->kings[t->side>0],0,f->moves);
    if(!n)return -MATE_SCORE+ply;
    int pending=t->table && d>=2;
    order(t,f,n,ply,hashmove,pending);
    int best=-INF,choice=f->moves[0];
    for(int i=0;i<n;i++){
        if(pending && f->priority[i]==0){order_remaining(t,f,i,n);pending=0;}
        int m=f->moves[i];Undo u;push(t,m,&u);
        int val;
        if(!i)val=-search(t,d-1,-beta,-alpha,ply+1);
        else{
            val=-search(t,d-1,-alpha-1,-alpha,ply+1);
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
    *entry=(Entry){t->key,t->ctx,best,d,ply,choice,best<=orig?3:best>=beta?2:1};
    return best;
}
EXPORT int bestmove(const Piece *board,int side,int redking,int blackking,int score,int gameply,
                    uint64_t key,uint64_t turn,const uint64_t *z,const int *pst,
                    const uint64_t *prior,int nprior,int depth,int play,int bounds,const double *table,Cancel cancel,
                    int *out,uint64_t *nodes){
    if(nprior<1 || nprior>241 || depth<1 || depth>80)return -1;
    Tree *t=calloc(1,sizeof(Tree));if(!t)return -1;
    t->stack=calloc(MAX_PLY,sizeof(Frame));t->tt=calloc(TT_SIZE,sizeof(Entry));
    if(!t->stack || !t->tt){free(t->stack);free(t->tt);free(t);return -1;}
    memcpy(t->b,board,90);t->side=side;t->kings[0]=blackking;t->kings[1]=redking;
    t->score=score;t->root_ply=gameply;t->key=key;t->turn=turn;t->z=z;t->pst=pst;
    memcpy(t->previous,prior,nprior*sizeof(uint64_t));t->previous_len=nprior;
    for(int i=0;i<nprior;i++)t->ctx+=mix(prior[i]);
    t->cancel=cancel;t->table=table;t->play=play;t->with_bounds=bounds;
    out[0]=-1;out[1]=0;out[2]=0;
    if(!draw(t,0) && legal(t->b,side,t->kings[side>0],1,t->stack[0].moves))out[0]=t->stack[0].moves[0];
    for(int d=1;d<=depth && out[0]>=0;d++){
        t->root_pick=-1;
        int val=search(t,d,-INF,INF,0);
        if(t->aborted)break;
        out[0]=t->root_pick;out[1]=val;out[2]=d;
        if(play && val>=MATE_SCORE-d)break;
    }
    *nodes=t->nodes;free(t->stack);free(t->tt);free(t);return 0;
}
