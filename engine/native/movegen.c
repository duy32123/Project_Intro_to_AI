/* Original XiangqiLab generator. Squares are indexed from a9, rank by rank.
   All board mutations in candidate() are restored before returning. */
#include <stdint.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

typedef int8_t Piece;
enum { P=1, N, B, R, C, A, K };
static const int dx[4]={0,0,1,-1},dy[4]={1,-1,0,0};
static const int hx[8]={1,-1,1,-1,2,2,-2,-2};
static const int hy[8]={2,2,-2,-2,1,-1,1,-1};
static int absval(int p){return p<0?-p:p;}
static int sq(int x,int y){return (unsigned)x<9 && (unsigned)y<10 ? y*9+x:-1;}
static int palace(int x,int y,int side){return x>=3 && x<=5 && (side==1? y>=7:y<=2);}
static int crossed(int y,int side){return side==1?y<=4:y>=5;}
static int has(const Piece *b,int x,int y,int p){int t=sq(x,y);return t>=0 && b[t]==p;}

EXPORT int attacked(const Piece *b,int t,int by,int king){
    int x=t%9,y=t/9;
    if(has(b,x,y+by,by*P) ||
       (crossed(y,by) && (has(b,x-1,y,by*P)||has(b,x+1,y,by*P)))) return 1;
    for(int j=0;j<8;j++){
        int sx=x-hx[j],sy=y-hy[j];
        if(has(b,sx,sy,by*N) && !b[sq(sx+hx[j]/2,sy+hy[j]/2)]) return 1;
    }
    for(int i=0;i<4;i++){
        int screen=0;
        for(int k=1;;k++){
            int u=sq(x+k*dx[i],y+k*dy[i]);
            if(u<0) break;
            int p=b[u];
            if(!p) continue;
            if(!screen){
                if(p==by*R || (p==by*K && ((king && dx[i]==0) || (k==1 && palace(x,y,by))))) return 1;
                screen=1;
            }else{
                if(p==by*C) return 1;
                break;
            }
        }
    }
    for(int a=-1;a<=1;a+=2) for(int d=-1;d<=1;d+=2){
        if(palace(x,y,by) && has(b,x+a,y+d,by*A)) return 1;
        if(!crossed(y,by) && has(b,x+2*a,y+2*d,by*B) && !b[sq(x+a,y+d)]) return 1;
    }
    return 0;
}

typedef struct {Piece *b; int side,king,first,count; int16_t *out;} Gen;
static int candidate(Gen *g,int s,int t){
    if(t<0) return 0;
    int p=g->b[s],q=g->b[t];
    if(q*g->side>0 || absval(q)==K) return 0;
    g->b[s]=0;g->b[t]=p;
    int ok=!attacked(g->b,absval(p)==K?t:g->king,-g->side,1);
    g->b[s]=p;g->b[t]=q;
    if(ok){g->out[g->count++]=(int16_t)(s*90+t);return g->first;}
    return 0;
}
EXPORT int legal(Piece *b,int side,int king,int first,int16_t *out){
    Gen g={b,side,king,first,0,out};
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
                    if(!b[t]){if(!screen && candidate(&g,s,t)) return g.count;}
                    else if(p==C && !screen) screen=1;
                    else {if(candidate(&g,s,t)) return g.count;break;}
                }
            }
        } else if(p==P){
            if(candidate(&g,s,sq(x,y-side))) return g.count;
            if(crossed(y,side) && (candidate(&g,s,sq(x+1,y)) || candidate(&g,s,sq(x-1,y)))) return g.count;
        } else if(p==N){
            /* Match reference geometry's (dx,dy) order for exact ties. */
            for(int a=-2;a<=2;a++) for(int d=-2;d<=2;d++){
                if(!a || !d || absval(a)+absval(d)!=3) continue;
                int t=sq(x+a,y+d);
                if(t>=0 && !b[sq(x+a/2,y+d/2)] && candidate(&g,s,t)) return g.count;
            }
        } else if(p==B || p==A){
            int jump=p==B?2:1;
            for(int a=-jump;a<=jump;a+=2*jump) for(int d=-jump;d<=jump;d+=2*jump){
                int t=sq(x+a,y+d);
                if(t<0) continue;
                if(p==B && (crossed(y+d,side) || b[sq(x+a/2,y+d/2)])) continue;
                if(p==A && !palace(x+a,y+d,side)) continue;
                if(candidate(&g,s,t)) return g.count;
            }
        } else if(p==K){
            static const int kx[4]={1,-1,0,0},ky[4]={0,0,1,-1};
            for(int j=0;j<4;j++)
                if(palace(x+kx[j],y+ky[j],side) && candidate(&g,s,sq(x+kx[j],y+ky[j]))) return g.count;
        }
    }
    return g.count;
}
