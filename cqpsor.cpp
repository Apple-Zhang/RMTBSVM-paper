#include <mex.h>
#include <string.h>

double dot(double *a, double *b, int length) {
    // early return, avoid loops
    switch (length) {
        case 0: return 0;
        case 1: return a[0]*b[0];
        case 2: return a[0]*b[0] + a[1]*b[1];
        case 3: return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
        case 4: return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
    }

    double res = 0;
    double *pa = a;
    double *pb = b;

    while (length--) {
        res += (*pa) * (*pb);
        pa++;
        pb++;
    }

    return res;
}

double step(double *q, double *e, size_t n, double *a, double c) {
    double residual = 0;
    double temp;
    double q_dot_a;
    double l_dot_oa;
    
    // residual vector
    double *r = a + n;

    for (int i = 0; i < n; i++) {
        // store old alpha
        temp = a[i];
        
        // compute dot products
        q_dot_a = dot(q + n*i, a, (int)n);
        l_dot_oa = dot(q + n*i, r, i);

        // update a[i]
        a[i] -= e[i] * (q_dot_a + l_dot_oa - 1);
        
        // trim to the box
        if (a[i] < 0) {
            a[i] = 0;
        }
        else if (a[i] > c) {
            a[i] = c;
        }

        // update buffer
        r[i] = a[i] - temp;

        // compute residual
        residual += r[i]*r[i];
    }

    return residual;
}

// quadratic programming with QPSOR.
void qp_solver(double *q, int n, double rho, double c, double eps, double *alpha) {
    double *a      = new double[n*2];
    double *cacheE = new double[n];
    double r;
    const int iter_max = 512;
    int t = iter_max;
    
    // initialize
    memset(a, 0, sizeof(double) * n*2);

    // cacheE = rho/E.
    for (int i = 0; i < n; i++) {
        cacheE[i] = rho / q[i*(n+1)];
    }

    // first step
    r = step(q, cacheE, n, a, c);
    
    // square eps for convenience of later computation
    eps *= eps;
    while (r > eps & t--) {
        r = step(q, cacheE, n, a, c);
        if (!iter_max) {
            mexPrintf("Warning: reach maximum iteration %d.\n", iter_max);
        }
    }

    memcpy(alpha, a, sizeof(double)*n);

    // free pointers
    delete[] a;
    delete[] cacheE;
}

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    double *q;
    double *a;
    double c;
    double rho;
    double eps;
    
    // check arguments;
    if (nrhs != 4) {
        mexErrMsgIdAndTxt("TWSVM:qpsor:invalidInputNumber", "Four input arguments required.");
    }
    if (nlhs != 1) {
        mexErrMsgIdAndTxt("TWSVM:qpsor:maxlhs", "Need ONE output arguments");
    }
    
    /* make sure that Q is type double */
    if (!mxIsDouble(prhs[0]) || mxIsComplex(prhs[0])) {
        mexErrMsgIdAndTxt("TWSVM:qpsor:notDoubleQ","Input matrix Q must be type double.");
    }
    
    size_t nc = mxGetM(prhs[0]);
    size_t nr = mxGetM(prhs[0]);

    // check square
    if (nc != nr) {
        mexErrMsgIdAndTxt("TWSVM:qpsor:QNotSquare", "Q must be a square matrix");
    }
    
    /* make sure the second input argument is type double */
    if (!mxIsScalar(prhs[1]) || !mxIsDouble(prhs[1])) {
        mexErrMsgIdAndTxt("TWSVM:qpsor:notDoubleRho","Input rho must be a double sclar.");
    }

    /* make sure the third input argument is type double */
    if (!mxIsScalar(prhs[2]) || !mxIsDouble(prhs[2])) {
        mexErrMsgIdAndTxt("TWSVM:qpsor:notDoubleC","Input C must be a double sclar.");
    }

    /* make sure the third input argument is type double */
    if (!mxIsScalar(prhs[3]) || !mxIsDouble(prhs[3])) {
        mexErrMsgIdAndTxt("TWSVM:qpsor:notDoubleEps","Input eps must be a double sclar.");
    }

    // output vector
    plhs[0] = mxCreateDoubleMatrix(nc, 1, mxREAL);

#if MX_HAS_INTERLEAVED_COMPLEX
    q = mxGetDoubles(prhs[0]);
    rho = mxGetScalar(prhs[1]);
    c = mxGetScalar(prhs[2]);
    eps = mxGetScalar(prhs[3]);
    a = mxGetDoubles(plhs[0]);
#else
    q = mxGetPr(prhs[0]);
    rho = mxGetScalar(prhs[1]);
    c = mxGetScalar(prhs[2]);
    eps = mxGetScalar(prhs[3]);
    a = mxGetPr(plhs[0]);
#endif
    
    qp_solver(q, (int)nc, rho, c, eps, a);
}