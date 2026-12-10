#ifndef STENCIL_H
#define STENCIL_H

#if defined(STENCIL_D3Q19)
    #define STENCIL_Q 19
    static const int STENCIL_C[STENCIL_Q][3] = {
        {0, 0, 0},
        {1, 0, 0},
        {-1, 0, 0},
        {0, 1, 0},
        {0, -1, 0},
        {0, 0, 1},
        {0, 0, -1},
        {1, 1, 0},
        {-1, -1, 0},
        {1, 0, 1},
        {-1, 0, -1},
        {0, 1, 1},
        {0, -1, -1},
        {1, -1, 0},
        {-1, 1, 0},
        {1, 0, -1},
        {-1, 0, 1},
        {0, 1, -1},
        {0, -1, 1}
    };
    static const double STENCIL_W[STENCIL_Q] = {
        1.0/3.0,
        1.0/18.0,
        1.0/18.0,
        1.0/18.0,
        1.0/18.0,
        1.0/18.0,
        1.0/18.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0
    };
#elif defined(STENCIL_D2Q9)
    #define STENCIL_Q 9
    // 2D runs as 3D with nz = 1, so the vectors have a z component of 0
    static const int STENCIL_C[STENCIL_Q][3] = {
        {0, 0, 0},
        {1, 0, 0},
        {0, 1, 0},
        {-1, 0, 0},
        {0, -1, 0},
        {1, 1, 0},
        {-1, 1, 0},
        {-1, -1, 0},
        {1, -1, 0}
    };
    static const double STENCIL_W[STENCIL_Q] = {
        4.0/9.0,
        1.0/9.0,
        1.0/9.0,
        1.0/9.0,
        1.0/9.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0,
        1.0/36.0
    };
#else
    #error "Compile with -DSTENCIL_D3Q19 or -DSTENCIL_D2Q9"
#endif

#endif
