/* XNET: perspective NNUE for XiangqiLab (research/nnue/train_px0.py). Layout (little endian, no header in the struct;
   the Python loader checks the b'XNET' magic + H + B and strips them):
     ft_w  int16 [1260][H]   feature-transformer weights, scale QA
     ft_b  int16 [H]          bias, scale QA
     out_w int16 [B][2H]      output weights per output bucket, scale QB; [0..H) side to move, [H..2H) opponent
     out_b int32 [B]          output bias, scale QA*QB
   Features: eval32_index(p, s, view) (1260 piece-square ids, view 0 Red-normalised, view 1 Black-normalised).
   Activation SCReLU: clamp(x, 0, QA)^2. Output (side to move, centipawn-like):
     (sum_j sq(us_j) w_j + sum_j sq(them_j) w_{H+j}) / QA  (C truncation)  + b  ->  * SCALE / (QA*QB)  (C truncation)
   Output bucket (B = 8): from the side to move's view, rooks r (0..2) and knights+cannons nc (0..4) of each side:
     XNET_B == 1 -> bucket 0.  Otherwise bucket = xnet_bucket(counts) (see below). */
#include <stdint.h>
#ifndef XNET_H
#define XNET_H 128
#endif
#ifndef XNET_B
#define XNET_B 1
#endif
#define XNET_QA 255
#define XNET_QB 64
#define XNET_SCALE 400
typedef struct {
    int16_t ft_w[1260][XNET_H];
    int16_t ft_b[XNET_H];
    int16_t out_w[XNET_B][2*XNET_H];
    int32_t out_b[XNET_B];
} XNet;
static void xnet_update(int16_t acc[2][XNET_H],const XNet *n,int p,int s,int sign){
    for(int view=0;view<2;view++){
        const int16_t *row=n->ft_w[eval32_index(p,s,view)];
        for(int j=0;j<XNET_H;j++)acc[view][j]+=sign*row[j];
    }
}
static void xnet_rebuild(int16_t acc[2][XNET_H],const XNet *n,const Piece *b){
    for(int v=0;v<2;v++)for(int j=0;j<XNET_H;j++)acc[v][j]=n->ft_b[j];
    for(int s=0;s<90;s++)if(b[s])xnet_update(acc,n,b[s],s,1);
}
/* Material bucket from the side to move: total rooks (0..4) and knights+cannons (0..8) on the board, 8 buckets:
   bucket = (rooks >= 3 ? 1 : 0)*4 + min(knights+cannons, 7)/2. Only used when XNET_B == 8. */
static int xnet_bucket(const Piece *b){
    int rooks=0,nc=0;
    for(int s=0;s<90;s++){int p=b[s]<0?-b[s]:b[s];if(p==R)rooks++;else if(p==N||p==C)nc++;}
    return (rooks>=3?4:0)+(nc>7?7:nc)/2;
}
static int xnet_eval(const int16_t acc[2][XNET_H],const XNet *n,int side,int bucket){
    const int16_t *us=acc[side>0?0:1],*them=acc[side>0?1:0];
    const int16_t *w=n->out_w[bucket];
    int64_t sum=0;
    for(int j=0;j<XNET_H;j++){int x=us[j]<0?0:us[j]>XNET_QA?XNET_QA:us[j];sum+=(int64_t)x*x*w[j];}
    for(int j=0;j<XNET_H;j++){int x=them[j]<0?0:them[j]>XNET_QA?XNET_QA:them[j];sum+=(int64_t)x*x*w[XNET_H+j];}
    sum/=XNET_QA;
    sum+=n->out_b[bucket];
    return (int)(sum*XNET_SCALE/(XNET_QA*XNET_QB));
}
