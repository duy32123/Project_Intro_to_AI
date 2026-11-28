/* XQLAB032 contract. File bytes are decoded in Python; struct ABI is fixed here.
   Unsaturated accumulators are exact int32, with two colour-normalized views. */
#include <math.h>
typedef struct {
    int8_t embedding[1260][32];
    int16_t bias[32];
    int8_t head[32];
    float scale;
} Eval32Net;
static int eval32_index(int p,int s,int view){
    if(view){p=-p;s=(9-s/9)*9+s%9;}
    return ((absval(p)-1)+7*(p<0))*90+s;
}
static void eval32_update(int acc[2][32],const Eval32Net *net,int p,int s,int sign){
    for(int view=0;view<2;view++){
        const int8_t *row=net->embedding[eval32_index(p,s,view)];
        for(int j=0;j<32;j++)acc[view][j]+=sign*row[j];
    }
}
static void eval32_rebuild(int acc[2][32],const Eval32Net *net,const Piece *b){
    for(int v=0;v<2;v++)for(int j=0;j<32;j++)acc[v][j]=net->bias[j];
    for(int s=0;s<90;s++)if(b[s])eval32_update(acc,net,b[s],s,1);
}
static int eval32_residual(const int acc[2][32],const Eval32Net *net){
    int dot=0;
    for(int j=0;j<32;j++){
        int a=acc[0][j],b=acc[1][j];
        a=a<0?0:a>128?128:a;b=b<0?0:b>128?128:b;
        dot+=(a-b)*net->head[j];
    }
    /* Match Python exactly: float32 scale promoted to double, then llround. */
    return (int)llround((double)dot*(double)net->scale*(400.0/128.0));
}
