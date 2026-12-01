#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
int main(int argc,char** argv){
    int count=0;
    auto error=cudaGetDeviceCount(&count);
    if(error!=cudaSuccess||count==0){
        std::fprintf(stderr,"Cognition GPU backend: %s (devices=%d)\n",cudaGetErrorString(error),count);
        return 1;
    }
    if(argc==2&&std::strcmp(argv[1],"--count")==0){std::printf("%d\n",count);return 0;}
    if(argc==2&&std::strcmp(argv[1],"--first-sm")==0){
        cudaDeviceProp p{};
        if(cudaGetDeviceProperties(&p,0)!=cudaSuccess)return 1;
        std::printf("%d\n",p.major*10+p.minor);return 0;
    }
    if(argc==2&&std::strcmp(argv[1],"--p2p")==0){
        for(int i=0;i<count;i++)for(int j=0;j<count;j++)if(i!=j){
            int can=0;
            if(cudaDeviceCanAccessPeer(&can,i,j)!=cudaSuccess||!can)return 1;
        }
        return 0;
    }
    if(argc==2&&std::strcmp(argv[1],"--first-uuid")==0){
        cudaDeviceProp p{};
        if(cudaGetDeviceProperties(&p,0)!=cudaSuccess)return 1;
        const auto& uuid=p.uuid;
        std::printf("GPU-");
        for(int i=0;i<16;i++){
            if(i==4||i==6||i==8||i==10)std::printf("-");
            std::printf("%02x",static_cast<unsigned char>(uuid.bytes[i]));
        }
        std::printf("\n");return 0;
    }
    for(int i=0;i<count;i++){
        cudaDeviceProp p{};
        if(cudaGetDeviceProperties(&p,i)!=cudaSuccess)return 1;
        std::printf("GPU %d: %s, SM %d.%d, memory=%zu MiB\n",i,p.name,p.major,p.minor,p.totalGlobalMem/(1024*1024));
        if(p.major*10+p.minor<COGNITION_MIN_SM){
            std::fprintf(stderr,"GPU %d needs an image built with CUDA_ARCH<=%d\n",i,p.major*10+p.minor);
            return 2;
        }
    }
    return 0;
}
