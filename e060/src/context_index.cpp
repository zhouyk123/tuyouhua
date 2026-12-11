// Each published table stores eight contiguous shard entries per bucket. A tag filters disk reads;
// every retained continuation must pass a token-for-token suffix comparison on the training shard.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
constexpr unsigned GROUP=8, MINLEN=5, MAXLEN=64, EOS=50256, MAXSHARDS=104;

inline uint32_t key(const uint16_t* x){
    uint32_t h=2166136261u;
    for(unsigned i=0;i<MINLEN;++i)h=(h^x[-int(i)])*16777619u;
    h^=h>>16;h*=0x85ebca6bu;return h^(h>>13);
}
extern "C" void build(const uint16_t* x,uint32_t n,uint64_t* table,unsigned bits){
    uint32_t mask=(1u<<bits)-1,hist=0;
    for(uint32_t i=0;i+1<n;++i){
        hist=x[i]==EOS?0:std::min(MINLEN,hist+1);
        if(hist==MINLEN){uint32_t h=key(x+i);table[h&mask]=(uint64_t(h)<<32)|(i+1);}
    }
}
extern "C" void pack(uint64_t* dst,const uint64_t* const* rows,int num,unsigned bits){
    const unsigned n=1u<<bits;
    for(unsigned i=0;i<n;++i) for(int j=0;j<num;++j)dst[GROUP*uint64_t(i)+j]=rows[j][i];
}
struct Cursor { unsigned pos;int shard; };
inline float weight(int depth,int num,float purity){
    float a=depth>=32?.985f:depth>=20?.96f:depth>=16?.88f:depth>=12?.70f:depth>=10?.51f:
            depth>=8?.32f:depth==7?.20f:depth==6?.105f:.055f;
    return a*(num>=3?1.f:num==2?.90f:.76f)*(.75f+.25f*purity);
}
extern "C" void query(const uint16_t* x,int n,int width,const uint16_t* const* corp,
    const uint64_t* const* groups,const uint32_t* sizes,int ns,unsigned bits,int threads,
    uint16_t* ids,uint16_t* counts,float* gate,uint8_t* depths,int keep){
    const uint32_t mask=(1u<<bits)-1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int row=0;row<(n+width-1)/width;++row){
        int history=0, old=0;
        std::array<Cursor,MAXSHARDS+8> previous,cur;
        for(int t=row*width;t<std::min(n,(row+1)*width);++t){
            history=x[t]==EOS?0:std::min(history+1,int(MAXLEN));
            if(history<int(MINLEN)){old=0;continue;}
            uint32_t h=key(x+t);int best=0,num=0;
            auto consider=[&](int shard,uint32_t pos){
                const auto* train=corp[shard]+pos;
                int d=0,limit=std::min(history,int(pos)+1);
                while(d<limit && x[t-d]==train[-d])++d;
                if(d<int(MINLEN)||d<best)return;
                if(d>best){best=d;num=0;}
                for(int j=0;j<num;++j)if(cur[j].pos==pos&&cur[j].shard==shard)return;
                cur[num++]={pos,shard};
            };
            for(int j=0;j<old;++j){
                auto c=previous[j];unsigned pos=c.pos+1;
                if(pos+1<sizes[c.shard] && corp[c.shard][pos]==x[t]) consider(c.shard,pos);
            }
            for(int g=0;GROUP*g<unsigned(ns);++g){
                const auto* entries=groups[g]+GROUP*uint64_t(h&mask);
                for(int j=0;j<int(GROUP)&&g*int(GROUP)+j<ns;++j){
                    uint64_t e=entries[j];if(e && uint32_t(e>>32)==h)consider(g*GROUP+j,uint32_t(e)-1);
                }
            }
            old=std::min(num,8); std::copy(cur.begin(),cur.begin()+old,previous.begin());
            if(!num)continue;
            std::array<uint16_t,MAXSHARDS+8> ys;
            for(int j=0;j<num;++j)ys[j]=corp[cur[j].shard][cur[j].pos+1];
            std::sort(ys.begin(),ys.begin()+num);
            auto f=counts+size_t(t)*keep;auto w=ids+size_t(t)*keep;
            int used=0,peak=0;
            for(int j=0;j<num;){
                int end=j+1;while(end<num&&ys[end]==ys[j])++end;
                int count=end-j,sel=used;peak=std::max(peak,count);
                if(used==keep){sel=std::min_element(f,f+keep)-f;if(count<=f[sel]){j=end;continue;}}
                else ++used;
                f[sel]=count;w[sel]=ys[j];j=end;
            }
            int retained=0;for(int j=0;j<used;++j)retained+=f[j];
            gate[t]=weight(best,num,float(peak)/num)*retained/num;
            depths[t]=best;
        }
    }
}
