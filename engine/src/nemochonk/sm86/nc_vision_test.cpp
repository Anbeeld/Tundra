// Compare the two NCX encoders on one image from the same BF16 checkpoint.
#include "nc_vision.hpp"
#include <cmath>
#include <cstdio>
static double f32(uint16_t x) {
    uint32_t bits = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}
int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: nc86_vision_test MODEL_DIR IMAGE\n"); return 2; }
    strata::nemochonk::SafetensorsDir st;
    std::string err;
    std::vector<float> chw;
    std::vector<uint16_t> out[2];
    int h=0,w=0;
    if (!st.open(argv[1],err) || !ncx_load_image_rgb(argv[2],0,0,chw,&h,&w)) {
        std::fprintf(stderr,"Input failed: %s\n",err.c_str()); return 1;
    }
    for (int i=0;i<2;++i) {
        NcxVision vis;
        int gh=0,gw=0;
        vis.threads=8;
        if (!strata::nemochonk::load_nano_vision(st,vis,i==1,err) ||
            !vis.encode(chw.data(),h,w,out[i],gh,gw,err) || out[i].empty() ||
            out[i].size()!=size_t(gh)*gw*3072) {
            std::fprintf(stderr,"%s\n",err.c_str()); return 1;
        }
        std::printf("%s %dx%d %.3f ms\n",vis.on_gpu()?"GPU":"CPU",gh,gw,vis.last_ms[3]);
    }
    if (out[0].size()!=out[1].size()) return 1;
    double worst=1,mean=0;
    for (size_t i=0;i<out[0].size();i+=3072) {
        double ab=0,aa=0,bb=0;
        for(int k=0;k<3072;++k) {
            const double a=f32(out[0][i+k]),b=f32(out[1][i+k]);
            aa+=a*a;bb+=b*b;ab+=a*b;
        }
        const double c=ab/std::sqrt(aa*bb);
        if (!std::isfinite(c)) return 1;
        worst=std::min(worst,c);mean+=c;
    }
    std::printf("token cosine: min=%.9f mean=%.9f\n",worst,mean*3072/out[0].size());
    return worst>=0.99 ? 0 : 1;
}
