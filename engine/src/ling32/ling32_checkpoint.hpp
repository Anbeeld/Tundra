#pragma once
#include <cstdint>
#include <cstddef>
namespace strata::ling32 {
// A checkpoint belongs to one live engine. MLA cache rows remain in place.
struct CheckpointShape {
    const void* model;
    int ctx, latent, device, first, last, layers;
    size_t state, history;
    bool matches(const CheckpointShape& b) const {
        return model==b.model && ctx==b.ctx && latent==b.latent && device==b.device &&
               first==b.first && last==b.last && layers==b.layers && state==b.state && history==b.history;
    }
    bool consume(size_t& left) const {
        if (!model || ctx<=0 || first<0 || first>=last || layers<0 || layers>last-first) return false;
        if (!layers) return true;
        if (!state || !history || state>left/sizeof(float)/layers) return false;
        left-=state*layers*sizeof(float);
        if (history>left/sizeof(float)/layers) return false;
        left-=history*layers*sizeof(float);
        return true;
    }
};
}
