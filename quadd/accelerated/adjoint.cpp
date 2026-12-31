// Double-precision tiled adjoint of the compact dense-CRX denoiser.
// No Torch ABI dependency. The Python wrapper owns and checks all CPU tensors.
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <memory>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <thread>
#include <vector>
#endif

namespace {
// A tile covers independent isometry columns. Keep real/imaginary arrays
// separate inside the tile so the compiler can vectorize over columns.
constexpr int lanes = 8;
using Vec = double __attribute__((vector_size(lanes * sizeof(double))));
struct alignas(64) Row { Vec r, i; };

inline double sum(const Vec &v) {
    double a = 0;
    for (int k=0; k<lanes; ++k) a += v[k];
    return a;
}

inline Row multiply(const double *p, const Row &a, bool adj=false) {
    const double x=p[0], y=adj ? -p[1] : p[1];
    return {x*a.r - y*a.i, x*a.i + y*a.r};
}
inline Row add(const Row &a, const Row &b) {
    return {a.r + b.r, a.i + b.i};
}
inline void accumulate(Row &v, const Row &g, const Row &x) {
    // g * conj(x), PyTorch's complex gradient convention for a real loss.
    v.r += g.r*x.r + g.i*x.i;
    v.i += g.i*x.r - g.r*x.i;
}

template<bool reverse>
inline void local(Row *x, Row *g, int n, int stride, const double *u, double *du) {
    Row part[4] = {};
    for (int base=0; base<n; base+=2*stride) {
        for (int a=base; a<base+stride; ++a) {
            const int b=a+stride;
            Row p=x[a], q=x[b];
            if constexpr (!reverse) {
                x[a]=add(multiply(u,p), multiply(u+2,q));
                x[b]=add(multiply(u+4,p), multiply(u+6,q));
            } else {
                // Recover X = U†Y and propagate G_X = U†G_Y in the same pass.
                x[a]=add(multiply(u,p,true), multiply(u+4,q,true));
                x[b]=add(multiply(u+2,p,true), multiply(u+6,q,true));
                Row ga=g[a], gb=g[b];
                accumulate(part[0],ga,x[a]); accumulate(part[1],ga,x[b]);
                accumulate(part[2],gb,x[a]); accumulate(part[3],gb,x[b]);
                g[a]=add(multiply(u,ga,true), multiply(u+4,gb,true));
                g[b]=add(multiply(u+2,ga,true), multiply(u+6,gb,true));
            }
        }
    }
    if constexpr (reverse) {
        for (int k=0;k<4;++k) {
            du[2*k] += sum(part[k].r);
            du[2*k+1] += sum(part[k].i);
        }
    }
}

inline Row rotate(const Row &p, const Row &q, double c, double s) {
    return {c*p.r + s*q.i, c*p.i - s*q.r};
}
template<bool reverse, bool prefix>
void controlled(Row *x, Row *g, int n, int stride, const double *cs, double *dh) {
    // Earlier wires control even layers, later wires control odd layers.
    // Control words do not include the target bit.
    int high=0;
    for (int base=0; base<n; base+=2*stride, ++high) {
        for (int low=0; low<stride; ++low) {
            const int j=prefix ? high : low;
            const double c=cs[2*j], s=reverse ? -cs[2*j+1] : cs[2*j+1];
            const int a=base+low, b=a+stride;
            Row p=x[a], q=x[b];
            if constexpr (reverse) {
                // dY/dh=-i X Y with h the *half* angle for this control word.
                Row ga=g[a], gb=g[b];
                dh[j] += sum((ga.r*q.i-ga.i*q.r)+(gb.r*p.i-gb.i*p.r));
                g[a]=rotate(ga,gb,c,s); g[b]=rotate(gb,ga,c,s);
            }
            x[a]=rotate(p,q,c,s); x[b]=rotate(q,p,c,s);
        }
    }
}

// On attention steps, perform the orthonormal X-basis change while the
// outgoing query is still in cache. H^tensor n is its own inverse/adjoint.
inline void hadamard(Row *x, int n, int d) {
    const double scale=1./std::sqrt(double(d));
    for (int stride=1;stride<d;stride*=2) {
        for (int i=0;i<n;i+=2*stride) {
            for (int k=i;k<i+stride;++k) {
                Row p=x[k], q=x[k+stride];
                x[k]=add(p,q);
                x[k+stride]={p.r-q.r,p.i-q.i};
            }
        }
    }
    for (int i=0;i<n;++i) { x[i].r *= scale; x[i].i *= scale; }
}

// A=[2d,2d], B=[d^2,4]. Each eight-lane tile covers two columns of A,
// each paired with the same four slots of B. Never allocate A (x) B or dX.
struct InputFactors {
    const double *a, *b;
    double *da, *db;

    template<bool reverse>
    void tile(Row *data, int d, int col, int worker) const {
        static_assert(lanes==8);
        const int side=2*d, inner=d*d;
        for (int i=0;i<side;++i) {
            const int offset=2*(i*side+col/4);
            Row u, ga={};
            for (int k=0;k<lanes;++k) {
                u.r[k]=a[offset+2*(k/4)];
                u.i[k]=a[offset+2*(k/4)+1];
            }
            for (int j=0;j<inner;++j) {
                Row &v=data[i*inner+j];
                Row t;
                for (int k=0;k<lanes;++k) {
                    t.r[k]=b[8*j+2*(k%4)];
                    t.i[k]=b[8*j+2*(k%4)+1];
                }
                if constexpr (reverse) {
                    // dA = sum dX conj(B), dB = sum dX conj(A).
                    accumulate(ga,v,t);
                    Row gb={};
                    accumulate(gb,v,u);
                    double *p=db+8*(worker*inner+j);
                    for (int k=0;k<4;++k) {
                        p[2*k]   += gb.r[k]+gb.r[k+4];
                        p[2*k+1] += gb.i[k]+gb.i[k+4];
                    }
                } else {
                    v={u.r*t.r-u.i*t.i, u.r*t.i+u.i*t.r};
                }
            }
            if constexpr (reverse) {
                // A's two columns are disjoint between workers. Only B needs
                // a worker reduction, performed after all tiles finish.
                for (int k=0;k<lanes;k+=4) {
                    da[offset+k/2]   = (ga.r[k]+ga.r[k+1])+(ga.r[k+2]+ga.r[k+3]);
                    da[offset+k/2+1] = (ga.i[k]+ga.i[k+1])+(ga.i[k+2]+ga.i[k+3]);
                }
            }
        }
    }
};

struct Sweep {
    int w, cols, layers, workers, d;
    const double *data, *dy, *local_u, *phase, *cs;
    double *dest, *partials;
    Row *scratch;
    InputFactors factors;

    // Targets on the least significant bits cannot couple two disjoint
    // windows. Apply their whole sequence while one window is still in L1.
    // Each window has at most 256 rows (32 KiB, or 64 KiB with adjoint).
    template<bool reverse, typename Gate>
    void wires(Gate gate) const {
        const int low=factors.a ? std::min(8,w) : 0;
        const int n=1<<w, window=1<<low;
        auto high_wires = [&] {
            for (int j=0;j<w-low;++j)
                gate(reverse ? w-low-1-j : j, 0, n);
        };
        if constexpr (!reverse) high_wires();
        if (low) {
            for (int base=0;base<n;base+=window)
                for (int j=0;j<low;++j)
                    gate(reverse ? w-1-j : w-low+j, base, window);
        }
        if constexpr (reverse) high_wires();
    }

    template<bool reverse>
    void run(int worker) const {
        const int n=1<<w;
        Row *x=scratch + worker*n*(reverse ? 2:1);
        Row *g=reverse ? x+n : nullptr;
        const int step=8*w+n+(n-2);
        for (int col=worker*lanes; col<cols; col+=workers*lanes) {
            // Map [m,s,c,j ; a,u] directly to [a,m,j,s,c,u] for readout.
            auto packed = [&](int i) {
                if (!d) return 2*(i*cols+col);
                const int row=(i/(n/2))*(n/2)+(i%d)*d*d+((i/d)%(d*d));
                return 2*((col/(cols/2)*n+row)*(cols/2)+col%(cols/2));
            };
            if (!reverse && factors.a) {
                factors.tile<false>(x,d,col,worker);
            } else {
                for (int i=0; i<n; ++i) {
                    const int pos=reverse ? packed(i) : 2*(i*cols+col);
                    for (int k=0; k<lanes; ++k) {
                        x[i].r[k]=data[pos+2*k]; x[i].i[k]=data[pos+2*k+1];
                        if constexpr (reverse) {
                            g[i].r[k]=dy[pos+2*k]; g[i].i[k]=dy[pos+2*k+1];
                        }
                    }
                }
            }
            if (reverse && d) {
                hadamard(x,n,d);
                hadamard(g,n,d);
            }
            for (int count=0; count<layers; ++count) {
                const int l=reverse ? layers-1-count : count;
                double *grad=reverse ? partials+(worker*layers+l)*step : nullptr;
                auto locals = [&] {
                    if (l==0) return; // first local gates applied to factored inputs
                    wires<reverse>([&](int wire, int base, int size) {
                        local<reverse>(x+base,reverse ? g+base : nullptr,size,
                                       1<<(w-1-wire),local_u+8*((l-1)*w+wire),
                                       reverse ? grad+8*wire : nullptr);
                    });
                };
                auto rotations = [&] {
                    wires<reverse>([&](int wire, int base, int size) {
                        const int m=(l&1) ? w-1-wire : wire;
                        if (!m) return;
                        const int stride=1<<(w-1-wire);
                        // Only prefix-controlled gates include the high bits
                        // of the window address in the control word.
                        const int offset=(1<<m)-2 + ((l&1) ? 0 : base/(2*stride));
                        const double *v=cs+2*(l*(n-2)+offset);
                        double *h=reverse ? grad+8*w+n+offset : nullptr;
                        Row *dg=reverse ? g+base : nullptr;
                        if (l&1) controlled<reverse,false>(x+base,dg,size,stride,v,h);
                        else controlled<reverse,true>(x+base,dg,size,stride,v,h);
                    });
                };
                if constexpr (reverse) rotations(); else locals();
                for (int i=0; i<n; ++i) {
                    const double *z=phase+2*(l*n+i);
                    if constexpr (reverse) {
                        // Y=exp(i phi)X, hence dL/dphi=Re <G_Y, iY>.
                        grad[8*w+i] += sum(g[i].i*x[i].r-g[i].r*x[i].i);
                        g[i]=multiply(z,g[i],true);
                    }
                    x[i]=multiply(z,x[i],reverse);
                }
                if constexpr (reverse) locals(); else rotations();
            }
            if (!reverse && d) hadamard(x,n,d);
            if (reverse && factors.a) {
                factors.tile<true>(g,d,col,worker);
                continue;
            }
            for (int i=0; i<n; ++i) {
                const int pos=reverse ? 2*(i*cols+col) : packed(i);
                const Row &r=reverse ? g[i]:x[i];
                for (int k=0; k<lanes; ++k) {
                    dest[pos+2*k]=r.r[k]; dest[pos+2*k+1]=r.i[k];
                }
            }
        }
    }
    static void worker(void *opaque, size_t i) {
        auto &s=*static_cast<Sweep*>(opaque);
        if (s.dy) s.run<true>(static_cast<int>(i));
        else s.run<false>(static_cast<int>(i));
    }
};
int launch(int w, int cols, int layers, int workers, int d, const double *data,
           const double *dy, const double *local_u, const double *phase,
           const double *cs, double *dest, double *partials, InputFactors factors) noexcept {
    if (w<2 || w>13 || cols<lanes || cols>4096 || cols%lanes || layers<1 || layers>64 ||
        workers<1 || workers>std::min(8,cols/lanes) || !phase || !cs ||
        (layers>1 && !local_u) || (dy && !partials) ||
        (d && (d<2 || d>16 || 2*d*d*d!=(1<<w) || cols%(2*lanes)))) return 1;
    if (factors.a) {
        if ((d!=4 && d!=8 && d!=16) || cols!=8*d || !factors.b ||
            (dy ? (!data || !factors.da || !factors.db) : !dest)) return 1;
    } else if (!data || !dest) return 1;
    try {
        std::unique_ptr<Row[]> buf(new Row[(1<<w)*workers*(dy ? 2:1)]);
        Sweep sweep{w,cols,layers,workers,d,data,dy,local_u,phase,cs,dest,partials,buf.get(),factors};
        if (workers==1) Sweep::worker(&sweep,0);
        else {
#ifdef __APPLE__
            dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, &sweep, Sweep::worker);
#else
            std::vector<std::thread> pool;
            pool.reserve(workers-1);
            try {
                for (int i=1; i<workers; ++i) pool.emplace_back(Sweep::worker,&sweep,i);
            } catch (...) {
                for (auto &worker:pool) worker.join();
                return 2;
            }
            Sweep::worker(&sweep,0);
            for (auto &worker:pool) worker.join();
#endif
        }
    } catch (...) { return 2; }
    return 0;
}
} // namespace

extern "C" int qsd_sweep(int w, int cols, int layers, int workers, int d, const double *data,
                         const double *dy, const double *local_u, const double *phase,
                         const double *cs, double *dest, double *partials) noexcept {
    return launch(w,cols,layers,workers,d,data,dy,local_u,phase,cs,dest,partials,{});
}

extern "C" int qsd_factored_sweep(int w, int cols, int layers, int workers, int d,
                                 const double *data, const double *dy, const double *local_u,
                                 const double *phase, const double *cs, double *dest,
                                 double *partials, const double *a, const double *b,
                                 double *da, double *db) noexcept {
    if (!a || !b) return 1;
    return launch(w,cols,layers,workers,d,data,dy,local_u,phase,cs,dest,partials,{a,b,da,db});
}
