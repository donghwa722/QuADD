// Cache-local contraction of outgoing memory for the Apple CPU backend.
// Each tile is one (m, j) branch. Stream groups through it so neither the
// forward graph nor the adjoint needs a batch of all conditioned operators.
#ifdef __APPLE__
#include <Availability.h>
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 130300
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <complex>
#include <memory>

namespace {
using Complex = std::complex<double>;
const Complex one(1.), zero(0.);
inline void gemm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k,
                 const Complex &alpha, const double *a, int lda, const double *b, int ldb,
                 const Complex &beta, double *out, int ldc) {
    cblas_zgemm(CblasRowMajor,ta,tb,m,n,k,&alpha,reinterpret_cast<const Complex*>(a),lda,
                reinterpret_cast<const Complex*>(b),ldb,&beta,reinterpret_cast<Complex*>(out),ldc);
}

void combine(int length, const double *a, const double *b, const double *z,
             double *__restrict op) {
    for (int i=0;i<length;i+=2) {
        op[i]   = z[0]*a[i]-z[1]*a[i+1]+z[2]*b[i]-z[3]*b[i+1];
        op[i+1] = z[1]*a[i]+z[0]*a[i+1]+z[3]*b[i]+z[2]*b[i+1];
    }
}

template<bool first>
void add_adjoint(int length, const double *z, const double *v,
                 double *__restrict a, double *__restrict b) {
    for (int i=0;i<length;i+=2) {
        a[i]   = (first ? 0. : a[i])   + (z[0]*v[i]+z[1]*v[i+1]);
        a[i+1] = (first ? 0. : a[i+1]) + (z[0]*v[i+1]-z[1]*v[i]);
        b[i]   = (first ? 0. : b[i])   + (z[2]*v[i]+z[3]*v[i+1]);
        b[i+1] = (first ? 0. : b[i+1]) + (z[2]*v[i+1]-z[3]*v[i]);
    }
}
}

extern "C" int qsd_readout(int d, int w, int batch, const double *columns,
                           const double *coeff, const double *ancillas, const double *grad,
                           double *out, double *dc) noexcept {
    const bool shared = !ancillas;
    if (d<2 || d>16 || w<1 || w>256 || batch<1 || batch>4096 || !columns ||
        !coeff || (shared && batch!=1) || !out || (grad && !dc)) return 1;
    // For a shared coefficient stack the two ancilla basis responses along
    // the system axis, yielding all four interference blocks in one product.
    const int s=shared ? 2*d : d, rows=s*d;
    const int half=2*d*d*w, length=2*rows*w, stride=2*d*half;
    try {
        std::unique_ptr<double[]> tmp(new double[3*length]);
        double *op=tmp.get(), *product=op+length, *adj=product+length;
        for (int j=0; j<2*d; ++j) {
            const int offset=j*half;
            for (int b=0; b<batch; ++b) {
                const double *c=coeff+2*b*w*w, *z=shared ? nullptr : ancillas+4*b;
                const int index=2*s*s*(b*2*d+j);
                if (shared) {
                    std::copy_n(columns+offset,half,op);
                    std::copy_n(columns+offset+stride,half,op+half);
                } else combine(length,columns+offset,columns+offset+stride,z,op);
                if (!grad) {
                    gemm(CblasNoTrans,CblasNoTrans,
                                rows,w,w,one,op,w,c,w,zero,product,w);
                    gemm(CblasNoTrans,CblasConjTrans,
                                s,s,d*w,one,product,d*w,op,d*w,zero,out+index,s);
                    continue;
                }
                // G is a general complex cotangent. M is the ancilla-weighted
                // operator reshaped as either [s,c*u] or [s*c,u].
                // dC += M† G M, dM = (G M) C† + (G† M) C.
                const double *g=grad+index;
                gemm(CblasNoTrans,CblasNoTrans,
                            s,d*w,s,one,g,s,op,d*w,zero,product,d*w);
                gemm(CblasConjTrans,CblasNoTrans,
                            w,w,rows,one,op,w,product,w,j ? one:zero,dc+2*b*w*w,w);
                gemm(CblasNoTrans,CblasConjTrans,
                            rows,w,w,one,product,w,c,w,zero,adj,w);
                gemm(CblasConjTrans,CblasNoTrans,
                            s,d*w,s,one,g,s,op,d*w,zero,product,d*w);
                gemm(CblasNoTrans,CblasNoTrans,
                            rows,w,w,one,product,w,c,w,one,adj,w);
                if (shared) {
                    std::copy_n(adj,half,out+offset);
                    std::copy_n(adj+half,half,out+offset+stride);
                } else if (b == 0) {
                    // Overwrite this record on its first group instead of
                    // clearing every column of a large operator in advance.
                    add_adjoint<true>(length,z,adj,out+offset,out+offset+stride);
                } else add_adjoint<false>(length,z,adj,out+offset,out+offset+stride);
            }
        }
    } catch (...) { return 2; }
    return 0;
}
#endif
