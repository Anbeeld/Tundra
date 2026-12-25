// Linux: link direct_file.cpp with -pthread -Wl,--wrap=open,--wrap=pread
#include "ling32_checkpoint.hpp"
#include "strata/platform/direct_file.hpp"
#include <atomic>
#include <cassert>
#include <fcntl.h>
#include <unistd.h>
#include <vector>
#include <cstring>
using namespace strata;
static bool refuse=false;
static std::atomic<bool> fail_read{false};
extern "C" int __real_open(const char*,int,...);
extern "C" int __wrap_open(const char* path,int flags,...) {
    if (refuse && (flags&O_DIRECT)) { errno=EINVAL; return -1; }
    return __real_open(path,flags);
}
extern "C" ssize_t __real_pread(int,void*,size_t,off_t);
extern "C" ssize_t __wrap_pread(int fd,void* buf,size_t n,off_t off) {
    if (fail_read.exchange(false)) { errno=EFAULT; return -1; }
    return __real_pread(fd,buf,n,off);
}
int main() {
    size_t cap=64;
    ling32::CheckpointShape a{&cap,4096,1,0,0,4,2,5,3};
    assert(a.consume(cap) && !cap);
    auto b=a;
    ++b.ctx; assert(!a.matches(b));
    b=a; ++b.device; assert(!a.matches(b));
    b=a; ++b.latent; assert(!a.matches(b));
    b=a; b.state=SIZE_MAX; cap=SIZE_MAX; assert(!b.consume(cap));
    char path[]="ling-test-XXXXXX";
    int fd=mkstemp(path);
    std::vector<unsigned char> data(1<<21);
    for(size_t j=0;j<data.size();++j) data[j]=j%251;
    assert(fd>=0 && write(fd,data.data(),data.size())==ssize_t(data.size()));
    platform::DirectFile f;
    std::string err;
    auto buf=f.alloc_aligned(8192);
    for(bool fallback:{false,true}) {
        refuse=fallback;
        assert(f.open_exact(path,err) && f.is_open());
        if (!fallback) fail_read=true;
        platform::Completion c;
        assert(f.submit(4096,buf,8192,5,err));
        assert(f.wait(&c,1,5000)==1 && c.ok && c.bytes==8192 && !memcmp(buf,data.data()+4096,8192));
        assert(f.submit(data.size()-4096,buf,8192,6,err));
        assert(f.wait(&c,1,5000)==1 && !c.ok);
        if(fallback) {
            assert(!ftruncate(fd,4097));
            assert(f.submit(4096,buf,8192,7,err));
            assert(f.wait(&c,1,5000)==1 && !c.ok);
        }
        f.close();
    }
    f.free_aligned(buf);
    close(fd); unlink(path);
}
