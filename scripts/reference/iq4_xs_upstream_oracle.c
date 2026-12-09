/* Minimal compiled transcription of pinned GGML IQ4_XS dequantization. */
#include <stdint.h>
static const int8_t kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
int ggml_iq4_xs_dequantize_fixture(const uint8_t *blocks, int64_t nblocks, float *out) {
    if (blocks == 0 || out == 0 || nblocks < 0) return 1;
    for (int64_t i=0;i<nblocks;++i) {
        const uint8_t *b=blocks+i*136;
        const uint16_t scale_bits=(uint16_t)b[0]|((uint16_t)b[1]<<8);
        union { uint16_t u; _Float16 f; } half; half.u=scale_bits;
        const float d=(float)half.f;
        const uint16_t sh=(uint16_t)b[2]|((uint16_t)b[3]<<8);
        for (int ib=0;ib<8;++ib) {
            const uint8_t sl=(uint8_t)((b[4+ib/2]>>(4*(ib%2)))&15);
            const int ls=(int)sl+(int)(((sh>>(2*ib))&3)<<4);
            const float dl=d*(float)(ls-32);
            const uint8_t *qs=b+8+ib*16;
            for(int j=0;j<16;++j){out[i*256+ib*32+j]=dl*kvalues_iq4nl[qs[j]&15];out[i*256+ib*32+16+j]=dl*kvalues_iq4nl[qs[j]>>4];}
        }
    }
    return 0;
}
