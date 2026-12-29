#pragma once
#include "xfoil_geom.hpp"
#include "xfoil_linalg.hpp"

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif

// Exact port of PSILIN (GEOLIN = false) for airfoil geometry af
// Outputs (optional pointers if non-null): psi, psi_ni, qtan1, qtan2, dzdg[1..n], dzdm[1..n], dqdg[1..n], dqdm[1..n]
inline void psilin(const AirfoilData& af,
                   const float* gam, const float (*gamu)[2], float alfa, float qinf,
                   int io, float xi, float yi, float nxi, float nyi,
                   bool siglin,
                   float* out_psi, float* out_psi_ni,
                   float* out_qtan1, float* out_qtan2,
                   float* dzdg, float* dzdm, float* dqdg, float* dqdm) {
    const int n = af.n;
    const float seps = (af.s[n] - af.s[1]) * 1.0e-5f;
    const float cosa = std::cos(alfa);
    const float sina = std::sin(alfa);

    if (dzdg) std::memset(dzdg + 1, 0, n * sizeof(float));
    if (dqdg) std::memset(dqdg + 1, 0, n * sizeof(float));
    if (dzdm) std::memset(dzdm + 1, 0, n * sizeof(float));
    if (dqdm) std::memset(dqdm + 1, 0, n * sizeof(float));

    float psi = 0.0f, psi_ni = 0.0f, qtan1 = 0.0f, qtan2 = 0.0f;
    const float scs = af.sharp ? 1.0f : (af.ante / af.dste);
    const float sds = af.sharp ? 0.0f : (af.aste / af.dste);

    const float* X = af.x;
    const float* Y = af.y;

    for (int jo = 1; jo <= n; ++jo) {
        int jp = jo + 1;
        int jm = jo - 1;
        int jq = jp + 1;
        if (jo == 1) {
            jm = jo;
        } else if (jo == n - 1) {
            jq = jp;
        } else if (jo == n) {
            jp = 1;
            float dx = X[jo] - X[jp];
            float dy = Y[jo] - Y[jp];
            if (dx * dx + dy * dy < seps * seps) break;
        }

        float dxp = X[jp] - X[jo];
        float dyp = Y[jp] - Y[jo];
        float dso = std::sqrt(dxp * dxp + dyp * dyp);
        if (dso == 0.0f) continue;

        float dsio = 1.0f / dso;
        float apan = af.apanel[jo];

        float rx1 = xi - X[jo];
        float ry1 = yi - Y[jo];
        float rx2 = xi - X[jp];
        float ry2 = yi - Y[jp];

        float sx = dxp * dsio;
        float sy = dyp * dsio;

        float x1 = sx * rx1 + sy * ry1;
        float x2 = sx * rx2 + sy * ry2;
        float yy = sx * ry1 - sy * rx1;

        float rs1 = rx1 * rx1 + ry1 * ry1;
        float rs2 = rx2 * rx2 + ry2 * ry2;

        float sgn = (io >= 1 && io <= n) ? 1.0f : (yy >= 0.0f ? 1.0f : -1.0f);

        float g1 = 0.0f, t1 = 0.0f;
        if (io != jo && rs1 > 0.0f) {
            g1 = std::log(rs1);
            t1 = std::atan2(sgn * x1, sgn * yy) + (0.5f - 0.5f * sgn) * PI_F;
        }
        float g2 = 0.0f, t2 = 0.0f;
        if (io != jp && rs2 > 0.0f) {
            g2 = std::log(rs2);
            t2 = std::atan2(sgn * x2, sgn * yy) + (0.5f - 0.5f * sgn) * PI_F;
        }

        float x1i = sx * nxi + sy * nyi;
        float x2i = x1i;
        float yyi = sx * nyi - sy * nxi;

        if (jo == n) {
            // TE panel contribution (label 11)
            float psig = 0.5f * yy * (g1 - g2) + x2 * (t2 - apan) - x1 * (t1 - apan);
            float pgam = 0.5f * x1 * g1 - 0.5f * x2 * g2 + x2 - x1 + yy * (t1 - t2);

            float psigx1 = -(t1 - apan);
            float psigx2 =  (t2 - apan);
            float psigyy = 0.5f * (g1 - g2);
            float pgamx1 = 0.5f * g1;
            float pgamx2 = -0.5f * g2;
            float pgamyy = t1 - t2;

            float psigni = psigx1 * x1i + psigx2 * x2i + psigyy * yyi;
            float pgamni = pgamx1 * x1i + pgamx2 * x2i + pgamyy * yyi;

            if (gamu) {
                float sigte1 =  0.5f * scs * (gamu[jp][0] - gamu[jo][0]);
                float sigte2 =  0.5f * scs * (gamu[jp][1] - gamu[jo][1]);
                float gamte1 = -0.5f * sds * (gamu[jp][0] - gamu[jo][0]);
                float gamte2 = -0.5f * sds * (gamu[jp][1] - gamu[jo][1]);
                qtan1 += HOPI_F * (psigni * sigte1 + pgamni * gamte1);
                qtan2 += HOPI_F * (psigni * sigte2 + pgamni * gamte2);
            }
            if (gam) {
                float sigte =  0.5f * scs * (gam[jp] - gam[jo]);
                float gamte = -0.5f * sds * (gam[jp] - gam[jo]);
                psi    += HOPI_F * (psig * sigte + pgam * gamte);
                psi_ni += HOPI_F * (psigni * sigte + pgamni * gamte);
            }
            if (dzdg) {
                float c = HOPI_F * (-psig * scs * 0.5f + pgam * sds * 0.5f);
                dzdg[jo] += c;
                dzdg[jp] -= c;
            }
            if (dqdg) {
                float c = HOPI_F * (psigni * 0.5f * scs - pgamni * 0.5f * sds);
                dqdg[jo] -= c;
                dqdg[jp] += c;
            }
            break;
        }

        if (siglin) {
            float x0 = 0.5f * (x1 + x2);
            float rs0 = x0 * x0 + yy * yy;
            float g0 = std::log(rs0);
            float t0 = std::atan2(sgn * x0, sgn * yy) + (0.5f - 0.5f * sgn) * PI_F;

            // 1-0 half-panel
            float dxinv = 1.0f / (x1 - x0);
            float psum = x0 * (t0 - apan) - x1 * (t1 - apan) + 0.5f * yy * (g1 - g0);
            float pdif = ((x1 + x0) * psum + rs1 * (t1 - apan) - rs0 * (t0 - apan) + (x0 - x1) * yy) * dxinv;

            float psx1 = -(t1 - apan);
            float psx0 =  (t0 - apan);
            float psyy = 0.5f * (g1 - g0);

            float pdx1 = ((x1 + x0) * psx1 + psum + 2.0f * x1 * (t1 - apan) - pdif) * dxinv;
            float pdx0 = ((x1 + x0) * psx0 + psum - 2.0f * x0 * (t0 - apan) + pdif) * dxinv;
            float pdyy = ((x1 + x0) * psyy + 2.0f * (x0 - x1 + yy * (t1 - t0))) * dxinv;

            float dsm = std::sqrt((X[jp] - X[jm]) * (X[jp] - X[jm]) + (Y[jp] - Y[jm]) * (Y[jp] - Y[jm]));
            float dsim = 1.0f / dsm;

            if (dzdm) {
                dzdm[jm] += QOPI_F * (-psum * dsim + pdif * dsim);
                dzdm[jo] += QOPI_F * (-psum * dsio - pdif * dsio);
                dzdm[jp] += QOPI_F * ( psum * (dsio + dsim) + pdif * (dsio - dsim));
            }
            if (dqdm) {
                float psni = psx1 * x1i + psx0 * 0.5f * (x1i + x2i) + psyy * yyi;
                float pdni = pdx1 * x1i + pdx0 * 0.5f * (x1i + x2i) + pdyy * yyi;
                dqdm[jm] += QOPI_F * (-psni * dsim + pdni * dsim);
                dqdm[jo] += QOPI_F * (-psni * dsio - pdni * dsio);
                dqdm[jp] += QOPI_F * ( psni * (dsio + dsim) + pdni * (dsio - dsim));
            }

            // 0-2 half-panel
            dxinv = 1.0f / (x0 - x2);
            psum = x2 * (t2 - apan) - x0 * (t0 - apan) + 0.5f * yy * (g0 - g2);
            pdif = ((x0 + x2) * psum + rs0 * (t0 - apan) - rs2 * (t2 - apan) + (x2 - x0) * yy) * dxinv;

            psx0 = -(t0 - apan);
            float psx2 =  (t2 - apan);
            psyy = 0.5f * (g0 - g2);

            pdx0 = ((x0 + x2) * psx0 + psum + 2.0f * x0 * (t0 - apan) - pdif) * dxinv;
            float pdx2 = ((x0 + x2) * psx2 + psum - 2.0f * x2 * (t2 - apan) + pdif) * dxinv;
            pdyy = ((x0 + x2) * psyy + 2.0f * (x2 - x0 + yy * (t0 - t2))) * dxinv;

            float dsp = std::sqrt((X[jq] - X[jo]) * (X[jq] - X[jo]) + (Y[jq] - Y[jo]) * (Y[jq] - Y[jo]));
            float dsip = 1.0f / dsp;

            if (dzdm) {
                dzdm[jo] += QOPI_F * (-psum * (dsip + dsio) - pdif * (dsip - dsio));
                dzdm[jp] += QOPI_F * ( psum * dsio - pdif * dsio);
                dzdm[jq] += QOPI_F * ( psum * dsip + pdif * dsip);
            }
            if (dqdm) {
                float psni = psx0 * 0.5f * (x1i + x2i) + psx2 * x2i + psyy * yyi;
                float pdni = pdx0 * 0.5f * (x1i + x2i) + pdx2 * x2i + pdyy * yyi;
                dqdm[jo] += QOPI_F * (-psni * (dsip + dsio) - pdni * (dsip - dsio));
                dqdm[jp] += QOPI_F * ( psni * dsio - pdni * dsio);
                dqdm[jq] += QOPI_F * ( psni * dsip + pdni * dsip);
            }
        }

        // Vortex panel contribution
        float dxinv = 1.0f / (x1 - x2);
        float psis = 0.5f * x1 * g1 - 0.5f * x2 * g2 + x2 - x1 + yy * (t1 - t2);
        float psid = ((x1 + x2) * psis + 0.5f * (rs2 * g2 - rs1 * g1 + x1 * x1 - x2 * x2)) * dxinv;

        float psx1 = 0.5f * g1;
        float psx2 = -0.5f * g2;
        float psyy = t1 - t2;

        float pdx1 = ((x1 + x2) * psx1 + psis - x1 * g1 - psid) * dxinv;
        float pdx2 = ((x1 + x2) * psx2 + psis + x2 * g2 + psid) * dxinv;
        float pdyy = ((x1 + x2) * psyy - yy * (g1 - g2)) * dxinv;

        float psni = psx1 * x1i + psx2 * x2i + psyy * yyi;
        float pdni = pdx1 * x1i + pdx2 * x2i + pdyy * yyi;

        if (gam) {
            float gsum = gam[jp] + gam[jo];
            float gdif = gam[jp] - gam[jo];
            psi    += QOPI_F * (psis * gsum + psid * gdif);
            psi_ni += QOPI_F * (gsum * psni + gdif * pdni);
        }
        if (gamu) {
            float gsum1 = gamu[jp][0] + gamu[jo][0];
            float gdif1 = gamu[jp][0] - gamu[jo][0];
            float gsum2 = gamu[jp][1] + gamu[jo][1];
            float gdif2 = gamu[jp][1] - gamu[jo][1];
            qtan1 += QOPI_F * (gsum1 * psni + gdif1 * pdni);
            qtan2 += QOPI_F * (gsum2 * psni + gdif2 * pdni);
        }
        if (dzdg) {
            dzdg[jo] += QOPI_F * (psis - psid);
            dzdg[jp] += QOPI_F * (psis + psid);
        }
        if (dqdg) {
            dqdg[jo] += QOPI_F * (psni - pdni);
            dqdg[jp] += QOPI_F * (psni + pdni);
        }
    }

    // Freestream terms
    psi    += qinf * (cosa * yi - sina * xi);
    psi_ni += qinf * (cosa * nyi - sina * nxi);
    qtan1  += qinf * nyi;
    qtan2  -= qinf * nxi;

    if (out_psi)    *out_psi    = psi;
    if (out_psi_ni) *out_psi_ni = psi_ni;
    if (out_qtan1)  *out_qtan1  = qtan1;
    if (out_qtan2)  *out_qtan2  = qtan2;
}

// Fused dual-normal PSILIN for XYWAKE: computes both (psi_x, psi_y) in ONE pass!
inline void psilin_grad(const AirfoilData& af, const float* gam, float alfa, float qinf,
                        int io, float xi, float yi, float& psi_x, float& psi_y) {
    const int n = af.n;
    const float seps = (af.s[n] - af.s[1]) * 1.0e-5f;
    const float cosa = std::cos(alfa);
    const float sina = std::sin(alfa);
    const float scs = af.sharp ? 1.0f : (af.ante / af.dste);
    const float sds = af.sharp ? 0.0f : (af.aste / af.dste);
    const float* X = af.x;
    const float* Y = af.y;

    float px = 0.0f, py = 0.0f;

    for (int jo = 1; jo <= n; ++jo) {
        int jp = (jo == n) ? 1 : jo + 1;
        if (jo == n) {
            float dx = X[jo] - X[jp], dy = Y[jo] - Y[jp];
            if (dx * dx + dy * dy < seps * seps) break;
        }
        float dxp = X[jp] - X[jo];
        float dyp = Y[jp] - Y[jo];
        float dso = std::sqrt(dxp * dxp + dyp * dyp);
        if (dso == 0.0f) continue;

        float dsio = 1.0f / dso;
        float apan = af.apanel[jo];

        float rx1 = xi - X[jo], ry1 = yi - Y[jo];
        float rx2 = xi - X[jp], ry2 = yi - Y[jp];
        float sx = dxp * dsio, sy = dyp * dsio;

        float x1 = sx * rx1 + sy * ry1;
        float x2 = sx * rx2 + sy * ry2;
        float yy = sx * ry1 - sy * rx1;
        float rs1 = rx1 * rx1 + ry1 * ry1;
        float rs2 = rx2 * rx2 + ry2 * ry2;
        float sgn = (yy >= 0.0f) ? 1.0f : -1.0f;

        float g1 = (rs1 > 0.0f) ? std::log(rs1) : 0.0f;
        float t1 = (rs1 > 0.0f) ? (std::atan2(sgn * x1, sgn * yy) + (0.5f - 0.5f * sgn) * PI_F) : 0.0f;
        float g2 = (rs2 > 0.0f) ? std::log(rs2) : 0.0f;
        float t2 = (rs2 > 0.0f) ? (std::atan2(sgn * x2, sgn * yy) + (0.5f - 0.5f * sgn) * PI_F) : 0.0f;

        // For (nxi=1, nyi=0): x1i = sx, yyi = -sy
        // For (nxi=0, nyi=1): x1i = sy, yyi =  sx
        if (jo == n) {
            float psigx1 = -(t1 - apan), psigx2 = (t2 - apan), psigyy = 0.5f * (g1 - g2);
            float pgamx1 = 0.5f * g1,    pgamx2 = -0.5f * g2,  pgamyy = t1 - t2;
            float sigte =  0.5f * scs * (gam[jp] - gam[jo]);
            float gamte = -0.5f * sds * (gam[jp] - gam[jo]);

            float psx_t = (psigx1 + psigx2) * sx - psigyy * sy;
            float pgx_t = (pgamx1 + pgamx2) * sx - pgamyy * sy;
            float psy_t = (psigx1 + psigx2) * sy + psigyy * sx;
            float pgy_t = (pgamx1 + pgamx2) * sy + pgamyy * sx;
            px += HOPI_F * (psx_t * sigte + pgx_t * gamte);
            py += HOPI_F * (psy_t * sigte + pgy_t * gamte);
            break;
        }

        float dxinv = 1.0f / (x1 - x2);
        float psis = 0.5f * x1 * g1 - 0.5f * x2 * g2 + x2 - x1 + yy * (t1 - t2);
        float psid = ((x1 + x2) * psis + 0.5f * (rs2 * g2 - rs1 * g1 + x1 * x1 - x2 * x2)) * dxinv;

        float psx1 = 0.5f * g1, psx2 = -0.5f * g2, psyy = t1 - t2;
        float pdx1 = ((x1 + x2) * psx1 + psis - x1 * g1 - psid) * dxinv;
        float pdx2 = ((x1 + x2) * psx2 + psis + x2 * g2 + psid) * dxinv;
        float pdyy = ((x1 + x2) * psyy - yy * (g1 - g2)) * dxinv;

        float gsum = gam[jp] + gam[jo];
        float gdif = gam[jp] - gam[jo];

        float psnx = (psx1 + psx2) * sx - psyy * sy;
        float pdnx = (pdx1 + pdx2) * sx - pdyy * sy;
        float psny = (psx1 + psx2) * sy + psyy * sx;
        float pdny = (pdx1 + pdx2) * sy + pdyy * sx;

        px += QOPI_F * (gsum * psnx + gdif * pdnx);
        py += QOPI_F * (gsum * psny + gdif * pdny);
    }
    (void)io;
    psi_x = px - qinf * sina;
    psi_y = py + qinf * cosa;
}

// Exact port of PSWLIN (wake source panel influence on node io)
// X, Y, APANEL are 1-based arrays covering 1..n+nw
inline void pswlin(const float* X, const float* Y, const float* APANEL, int n, int nw,
                   int io, float xi, float yi, float nxi, float nyi,
                   float* dzdm_wake, float* dqdm_wake) {
    // dzdm_wake[1..nw], dqdm_wake[1..nw] correspond to global indices n+1..n+nw
    if (dzdm_wake) std::memset(dzdm_wake + 1, 0, nw * sizeof(float));
    if (dqdm_wake) std::memset(dqdm_wake + 1, 0, nw * sizeof(float));

    for (int jo = n + 1; jo <= n + nw - 1; ++jo) {
        int jp = jo + 1;
        int jm = (jo == n + 1) ? jo : (jo - 1);
        int jq = (jo == n + nw - 1) ? jp : (jp + 1);

        int wo = jo - n, wp = jp - n, wm = jm - n, wq = jq - n;

        float dxp = X[jp] - X[jo];
        float dyp = Y[jp] - Y[jo];
        float dso = std::sqrt(dxp * dxp + dyp * dyp);
        float dsio = 1.0f / dso;
        float apan = APANEL[jo];

        float rx1 = xi - X[jo], ry1 = yi - Y[jo];
        float rx2 = xi - X[jp], ry2 = yi - Y[jp];
        float sx = dxp * dsio, sy = dyp * dsio;

        float x1 = sx * rx1 + sy * ry1;
        float x2 = sx * rx2 + sy * ry2;
        float yy = sx * ry1 - sy * rx1;
        float rs1 = rx1 * rx1 + ry1 * ry1;
        float rs2 = rx2 * rx2 + ry2 * ry2;

        float sgn = (io >= n + 1 && io <= n + nw) ? 1.0f : (yy >= 0.0f ? 1.0f : -1.0f);

        float g1 = 0.0f, t1 = 0.0f;
        if (io != jo && rs1 > 0.0f) {
            g1 = std::log(rs1);
            t1 = std::atan2(sgn * x1, sgn * yy) - (0.5f - 0.5f * sgn) * PI_F;
        }
        float g2 = 0.0f, t2 = 0.0f;
        if (io != jp && rs2 > 0.0f) {
            g2 = std::log(rs2);
            t2 = std::atan2(sgn * x2, sgn * yy) - (0.5f - 0.5f * sgn) * PI_F;
        }

        float x1i = sx * nxi + sy * nyi;
        float x2i = x1i;
        float yyi = sx * nyi - sy * nxi;

        float x0 = 0.5f * (x1 + x2);
        float rs0 = x0 * x0 + yy * yy;
        float g0 = std::log(rs0);
        float t0 = std::atan2(sgn * x0, sgn * yy) - (0.5f - 0.5f * sgn) * PI_F;

        // 1-0 half-panel
        float dxinv = 1.0f / (x1 - x0);
        float psum = x0 * (t0 - apan) - x1 * (t1 - apan) + 0.5f * yy * (g1 - g0);
        float pdif = ((x1 + x0) * psum + rs1 * (t1 - apan) - rs0 * (t0 - apan) + (x0 - x1) * yy) * dxinv;

        float psx1 = -(t1 - apan);
        float psx0 =  (t0 - apan);
        float psyy = 0.5f * (g1 - g0);
        float pdx1 = ((x1 + x0) * psx1 + psum + 2.0f * x1 * (t1 - apan) - pdif) * dxinv;
        float pdx0 = ((x1 + x0) * psx0 + psum - 2.0f * x0 * (t0 - apan) + pdif) * dxinv;
        float pdyy = ((x1 + x0) * psyy + 2.0f * (x0 - x1 + yy * (t1 - t0))) * dxinv;

        float dsm = std::sqrt((X[jp] - X[jm]) * (X[jp] - X[jm]) + (Y[jp] - Y[jm]) * (Y[jp] - Y[jm]));
        float dsim = 1.0f / dsm;

        if (dzdm_wake) {
            dzdm_wake[wm] += QOPI_F * (-psum * dsim + pdif * dsim);
            dzdm_wake[wo] += QOPI_F * (-psum * dsio - pdif * dsio);
            dzdm_wake[wp] += QOPI_F * ( psum * (dsio + dsim) + pdif * (dsio - dsim));
        }
        if (dqdm_wake) {
            float psni = psx1 * x1i + psx0 * 0.5f * (x1i + x2i) + psyy * yyi;
            float pdni = pdx1 * x1i + pdx0 * 0.5f * (x1i + x2i) + pdyy * yyi;
            dqdm_wake[wm] += QOPI_F * (-psni * dsim + pdni * dsim);
            dqdm_wake[wo] += QOPI_F * (-psni * dsio - pdni * dsio);
            dqdm_wake[wp] += QOPI_F * ( psni * (dsio + dsim) + pdni * (dsio - dsim));
        }

        // 0-2 half-panel
        dxinv = 1.0f / (x0 - x2);
        psum = x2 * (t2 - apan) - x0 * (t0 - apan) + 0.5f * yy * (g0 - g2);
        pdif = ((x0 + x2) * psum + rs0 * (t0 - apan) - rs2 * (t2 - apan) + (x2 - x0) * yy) * dxinv;

        psx0 = -(t0 - apan);
        float psx2 =  (t2 - apan);
        psyy = 0.5f * (g0 - g2);
        pdx0 = ((x0 + x2) * psx0 + psum + 2.0f * x0 * (t0 - apan) - pdif) * dxinv;
        float pdx2 = ((x0 + x2) * psx2 + psum - 2.0f * x2 * (t2 - apan) + pdif) * dxinv;
        pdyy = ((x0 + x2) * psyy + 2.0f * (x2 - x0 + yy * (t0 - t2))) * dxinv;

        float dsp = std::sqrt((X[jq] - X[jo]) * (X[jq] - X[jo]) + (Y[jq] - Y[jo]) * (Y[jq] - Y[jo]));
        float dsip = 1.0f / dsp;

        if (dzdm_wake) {
            dzdm_wake[wo] += QOPI_F * (-psum * (dsip + dsio) - pdif * (dsip - dsio));
            dzdm_wake[wp] += QOPI_F * ( psum * dsio - pdif * dsio);
            dzdm_wake[wq] += QOPI_F * ( psum * dsip + pdif * dsip);
        }
        if (dqdm_wake) {
            float psni = psx0 * 0.5f * (x1i + x2i) + psx2 * x2i + psyy * yyi;
            float pdni = pdx0 * 0.5f * (x1i + x2i) + pdx2 * x2i + pdyy * yyi;
            dqdm_wake[wo] += QOPI_F * (-psni * (dsip + dsio) - pdni * (dsip - dsio));
            dqdm_wake[wp] += QOPI_F * ( psni * dsio - pdni * dsio);
            dqdm_wake[wq] += QOPI_F * ( psni * dsip + pdni * dsip);
        }
    }
}

// Compute and cache geometry-only inviscid operators (GGCALC + airfoil part of QDCALC)
inline void ensure_airfoil_inviscid(AirfoilData& af) {
    if (af.lgamu && af.lqaij && af.ladij) return;
    const int n = af.n;
    const int n1 = n + 1;
    const int ld = pad16(n1);
    af.ld_n = ld;
    af.aij_lu.assign(n1 * ld, 0.0f);
    af.aij_piv.resize(n1);

    // Pack RHS = [GAMU(:,1), GAMU(:,2), BIJ_air(:,1..N)] into one (n+1) x ld_rhs matrix
    const int nrhs = n + 2;
    const int ld_rhs = pad16(nrhs);
    std::vector<float> rhs(n1 * ld_rhs, 0.0f);

    float dzdg[IQX + 2], dzdm[IQX + 2], dqdg[IQX + 2], dqdm[IQX + 2];

    for (int i = 1; i <= n; ++i) {
        psilin(af, nullptr, nullptr, 0.0f, 1.0f,
               i, af.x[i], af.y[i], af.nx[i], af.ny[i], true,
               nullptr, nullptr, nullptr, nullptr,
               dzdg, dzdm, nullptr, nullptr);

        float* arow = af.aij_lu.data() + (i - 1) * ld;
        float* rrow = rhs.data() + (i - 1) * ld_rhs;
        for (int j = 1; j <= n; ++j) {
            arow[j - 1] = dzdg[j];
            rrow[2 + (j - 1)] = -dzdm[j];
        }
        arow[n] = -1.0f;
        rrow[0] = -af.y[i];  // -RES1 = -QINF*Y(I)
        rrow[1] =  af.x[i];  // -RES2 = +QINF*X(I)
    }

    // Kutta condition (row n+1 -> 0-based row n)
    {
        float* arow = af.aij_lu.data() + n * ld;
        arow[0] = 1.0f;
        arow[n - 1] = 1.0f;
    }

    // Sharp TE bisector control point replaces row n (0-based row n-1)
    if (af.sharp) {
        const float bwt = 0.1f;
        float ag1 = std::atan2(-af.yp[1], -af.xp[1]);
        float ag2 = atanc(af.yp[n], af.xp[n], ag1);
        float abis = 0.5f * (ag1 + ag2);
        float cbis = std::cos(abis);
        float sbis = std::sin(abis);
        float ds1 = std::sqrt((af.x[1] - af.x[2]) * (af.x[1] - af.x[2]) + (af.y[1] - af.y[2]) * (af.y[1] - af.y[2]));
        float ds2 = std::sqrt((af.x[n] - af.x[n - 1]) * (af.x[n] - af.x[n - 1]) + (af.y[n] - af.y[n - 1]) * (af.y[n] - af.y[n - 1]));
        float dsmin = std::min(ds1, ds2);
        float xbis = af.xte - bwt * dsmin * cbis;
        float ybis = af.yte - bwt * dsmin * sbis;

        psilin(af, nullptr, nullptr, 0.0f, 1.0f,
               0, xbis, ybis, -sbis, cbis, true,
               nullptr, nullptr, nullptr, nullptr,
               nullptr, nullptr, dqdg, dqdm);

        float* arow = af.aij_lu.data() + (n - 1) * ld;
        float* rrow = rhs.data() + (n - 1) * ld_rhs;
        for (int j = 1; j <= n; ++j) {
            arow[j - 1] = dqdg[j];
            rrow[2 + (j - 1)] = -dqdm[j];
        }
        arow[n] = 0.0f;
        rrow[0] = -cbis;
        rrow[1] = -sbis;
    }

    // Blocked AVX-512 LU + multi-RHS solve for GAMU AND DIJ_airfoil in one shot!
    lu_factor_blocked(af.aij_lu.data(), n1, ld, af.aij_piv.data());
    lu_solve_multi(af.aij_lu.data(), n1, ld, af.aij_piv.data(), rhs.data(), nrhs, ld_rhs);

    for (int i = 1; i <= n1; ++i) {
        af.gamu[i][0] = rhs[(i - 1) * ld_rhs + 0];
        af.gamu[i][1] = rhs[(i - 1) * ld_rhs + 1];
    }
    for (int i = 1; i <= n; ++i) {
        af.qinvu_air[i][0] = af.gamu[i][0];
        af.qinvu_air[i][1] = af.gamu[i][1];
    }

    af.dij_air.assign(n * ld, 0.0f);
    for (int i = 0; i < n; ++i) {
        std::memcpy(af.dij_air.data() + i * ld, rhs.data() + i * ld_rhs + 2, n * sizeof(float));
    }

    af.lgamu = true;
    af.lqaij = true;
    af.ladij = true;
}

// Build wake trajectory + wake QINVU + full DIJ for (Airfoil, alpha_rad, waklen)
// Matches XYWAKE (NW = N/8 + 2), QWCALC, QDCALC from Windows XFOIL 6.99!
inline void build_wake_cache(const AirfoilData& af, float alpha_rad, float waklen, WakeCache& wc) {
    const int n = af.n;
    const int nw = std::min(n / 8 + 2, IWX); // exact Windows XFOIL 6.99
    const int ntot = n + nw;
    const int ld_tot = pad16(ntot);

    wc.alpha_rad = alpha_rad;
    wc.waklen = waklen;
    wc.n = n;
    wc.nw = nw;
    wc.ntot = ntot;
    wc.ld_tot = ld_tot;

    // Temporary combined X, Y, S, NX, NY, APANEL (1..n+nw)
    float X[IZX + 2], Y[IZX + 2], S[IZX + 2], NX[IZX + 2], NY[IZX + 2], AP[IZX + 2];
    std::memcpy(X + 1,  af.x + 1,      n * sizeof(float));
    std::memcpy(Y + 1,  af.y + 1,      n * sizeof(float));
    std::memcpy(S + 1,  af.s + 1,      n * sizeof(float));
    std::memcpy(NX + 1, af.nx + 1,     n * sizeof(float));
    std::memcpy(NY + 1, af.ny + 1,     n * sizeof(float));
    std::memcpy(AP + 1, af.apanel + 1, n * sizeof(float));

    // Current inviscid GAM for alpha_rad
    float cosa = std::cos(alpha_rad);
    float sina = std::sin(alpha_rad);
    float gam[IQX + 2];
    for (int i = 1; i <= n; ++i) {
        gam[i] = cosa * af.gamu[i][0] + sina * af.gamu[i][1];
    }

    // Wake stretched arc lengths
    float swake[IWX + 2];
    float ds1 = 0.5f * ((af.s[2] - af.s[1]) + (af.s[n] - af.s[n - 1]));
    setexp(swake, ds1, waklen * af.chord, nw);

    // First wake point
    int i0 = n + 1;
    float sx = 0.5f * (af.yp[n] - af.yp[1]);
    float sy = 0.5f * (af.xp[1] - af.xp[n]);
    float smod = std::sqrt(sx * sx + sy * sy);
    NX[i0] = sx / smod;
    NY[i0] = sy / smod;
    X[i0] = af.xte - 0.0001f * NY[i0];
    Y[i0] = af.yte + 0.0001f * NX[i0];
    S[i0] = af.s[n];

    float psi_x, psi_y;
    psilin_grad(af, gam, alpha_rad, 1.0f, i0, X[i0], Y[i0], psi_x, psi_y);
    float gmod = std::sqrt(psi_x * psi_x + psi_y * psi_y);
    NX[i0 + 1] = -psi_x / gmod;
    NY[i0 + 1] = -psi_y / gmod;
    AP[i0] = std::atan2(psi_y, psi_x);

    for (int i = n + 2; i <= n + nw; ++i) {
        float ds = swake[i - n] - swake[i - n - 1];
        X[i] = X[i - 1] - ds * NY[i];
        Y[i] = Y[i - 1] + ds * NX[i];
        S[i] = S[i - 1] + ds;
        if (i == n + nw) break;
        psilin_grad(af, gam, alpha_rad, 1.0f, i, X[i], Y[i], psi_x, psi_y);
        gmod = std::sqrt(psi_x * psi_x + psi_y * psi_y);
        NX[i + 1] = -psi_x / gmod;
        NY[i + 1] = -psi_y / gmod;
        AP[i] = std::atan2(psi_y, psi_x);
    }
    AP[n + nw] = AP[n + nw - 1];

    for (int iw = 1; iw <= nw; ++iw) {
        wc.wx[iw] = X[n + iw];
        wc.wy[iw] = Y[n + iw];
        wc.ws[iw] = S[n + iw];
        wc.wnx[iw] = NX[n + iw];
        wc.wny[iw] = NY[n + iw];
        wc.wapanel[iw] = AP[n + iw];
    }

    // QWCALC: inviscid wake velocities for alpha = 0, 90
    wc.qinvu_wake[1][0] = af.qinvu_air[n][0];
    wc.qinvu_wake[1][1] = af.qinvu_air[n][1];

    // QDCALC: assemble full DIJ[ntot x ld_tot]
    wc.dij.assign(ntot * ld_tot, 0.0f);
    // Copy cached airfoil DIJ(0..n-1, 0..n-1)
    for (int i = 0; i < n; ++i) {
        std::memcpy(wc.dij.data() + i * ld_tot, af.dij_air.data() + i * af.ld_n, n * sizeof(float));
    }

    // Wake source columns on airfoil: BIJ_wake[(n+1) x ld_w]
    const int ld_w = pad16(nw);
    std::vector<float> bij_w((n + 1) * ld_w, 0.0f);
    float dzdm_w[IWX + 2], dqdm_w[IWX + 2];

    for (int i = 1; i <= n; ++i) {
        pswlin(X, Y, AP, n, nw, i, X[i], Y[i], NX[i], NY[i], dzdm_w, nullptr);
        float* brow = bij_w.data() + (i - 1) * ld_w;
        for (int iw = 1; iw <= nw; ++iw) brow[iw - 1] = -dzdm_w[iw];
    }
    // Kutta row (n) is already 0; sharp TE row (n-1) is zeroed per QDCALC lines 1190-1194
    if (af.sharp) {
        std::memset(bij_w.data() + (n - 1) * ld_w, 0, nw * sizeof(float));
    }

    lu_solve_multi(af.aij_lu.data(), n + 1, af.ld_n, af.aij_piv.data(), bij_w.data(), nw, ld_w);

    for (int i = 0; i < n; ++i) {
        std::memcpy(wc.dij.data() + i * ld_tot + n, bij_w.data() + i * ld_w, nw * sizeof(float));
    }

    // Wake points: compute CIJ[nw x ld_n] and direct wake DQDM + fused QWCALC!
    const int ld_cij = pad16(n);
    std::vector<float> cij(nw * ld_cij, 0.0f);
    float dqdg[IQX + 2], dqdm[IQX + 2];

    for (int iw = 1; iw <= nw; ++iw) {
        int i = n + iw;
        float qt1 = 0.0f, qt2 = 0.0f;
        psilin(af, nullptr, af.gamu, 0.0f, 1.0f,
               i, X[i], Y[i], NX[i], NY[i], true,
               nullptr, nullptr, &qt1, &qt2,
               nullptr, nullptr, dqdg, dqdm);
        if (iw >= 2) {
            wc.qinvu_wake[iw][0] = qt1;
            wc.qinvu_wake[iw][1] = qt2;
        }
        float* crow = cij.data() + (iw - 1) * ld_cij;
        float* drow = wc.dij.data() + (i - 1) * ld_tot;
        for (int j = 1; j <= n; ++j) {
            crow[j - 1] = dqdg[j];
            drow[j - 1] = dqdm[j];
        }
        pswlin(X, Y, AP, n, nw, i, X[i], Y[i], NX[i], NY[i], nullptr, dqdm_w);
        for (int jw = 1; jw <= nw; ++jw) {
            drow[n + jw - 1] = dqdm_w[jw];
        }
    }

    // DIJ(n..n+nw-1, 0..n+nw-1) += CIJ(0..nw-1, 0..n-1) * DIJ(0..n-1, 0..n+nw-1)
    gemm_add(nw, ntot, n,
             cij.data(), ld_cij,
             wc.dij.data(), ld_tot,
             wc.dij.data() + n * ld_tot, ld_tot);

    // First wake point (row n) equals TE (row n-1)
    std::memcpy(wc.dij.data() + n * ld_tot, wc.dij.data() + (n - 1) * ld_tot, ntot * sizeof(float));
}

// Flow/compressibility utilities matching XFOIL 6.99
inline void mrcl(SolverState& st, float cls, float& m_cls, float& r_cls) {
    float cla = std::max(cls, 1.0e-6f);
    if (st.matyp == 1) {
        st.minf = st.minf1;
        m_cls = 0.0f;
    } else if (st.matyp == 2) {
        st.minf = st.minf1 / std::sqrt(cla);
        m_cls = -0.5f * st.minf / cla;
    } else {
        st.minf = st.minf1;
        m_cls = 0.0f;
    }

    if (st.retyp == 1) {
        st.reinf = st.reinf1;
        r_cls = 0.0f;
    } else if (st.retyp == 2) {
        st.reinf = st.reinf1 / std::sqrt(cla);
        r_cls = -0.5f * st.reinf / cla;
    } else {
        st.reinf = st.reinf1 / cla;
        r_cls = -st.reinf / cla;
    }

    if (st.minf >= 0.99f) {
        st.minf = 0.99f;
        m_cls = 0.0f;
    }
    float rrat = (st.reinf1 > 0.0f) ? (st.reinf / st.reinf1) : 1.0f;
    if (rrat > 100.0f) {
        st.reinf = st.reinf1 * 100.0f;
        r_cls = 0.0f;
    }
}

inline void comset(SolverState& st) {
    float beta = std::sqrt(1.0f - st.minf * st.minf);
    float beta_msq = -0.5f / beta;
    float opb = 1.0f + beta;
    st.tklam = (st.minf * st.minf) / (opb * opb);
    st.tkl_msq = 1.0f / (opb * opb) - 2.0f * st.tklam / opb * beta_msq;
    if (st.minf == 0.0f) {
        st.cpstar = -999.0f;
        st.qstar = 999.0f;
    } else {
        st.cpstar = (2.0f / (st.gamma * st.minf * st.minf))
                  * (std::pow((1.0f + 0.5f * st.gamm1 * st.minf * st.minf) / (1.0f + 0.5f * st.gamm1),
                              st.gamma / st.gamm1) - 1.0f);
        st.qstar = (st.qinf / st.minf)
                 * std::sqrt((1.0f + 0.5f * st.gamm1 * st.minf * st.minf) / (1.0f + 0.5f * st.gamm1));
    }
}

inline void cpcalc(int n, const float* q, float qinf, float minf, float* cp) {
    float beta = std::sqrt(1.0f - minf * minf);
    float bfac = 0.5f * minf * minf / (1.0f + beta);
    float inv_q = 1.0f / qinf;
    for (int i = 1; i <= n; ++i) {
        float qi = q[i] * inv_q;
        float cpinc = 1.0f - qi * qi;
        cp[i] = cpinc / (beta + bfac * cpinc);
    }
}

inline void clcalc(SolverState& st) {
    int n = st.n;
    float sa = std::sin(st.alfa), ca = std::cos(st.alfa);
    float beta = std::sqrt(1.0f - st.minf * st.minf);
    float beta_msq = -0.5f / beta;
    float bfac = 0.5f * st.minf * st.minf / (1.0f + beta);
    float bfac_msq = 0.5f / (1.0f + beta) - bfac / (1.0f + beta) * beta_msq;
    float inv_q2 = 1.0f / (st.qinf * st.qinf);

    float cl = 0.0f, cm = 0.0f, cdp = 0.0f, cl_alf = 0.0f, cl_msq = 0.0f;

    float cginc = 1.0f - st.gam[1] * st.gam[1] * inv_q2;
    float den = beta + bfac * cginc;
    float cpg1 = cginc / den;
    float cpg1_msq = -cpg1 / den * (beta_msq + bfac_msq * cginc);
    float cpg1_alf = ((1.0f - bfac * cpg1) / den) * (-2.0f * st.gam[1] * inv_q2) * st.gam_a[1];

    for (int i = 1; i <= n; ++i) {
        int ip = (i == n) ? 1 : i + 1;
        cginc = 1.0f - st.gam[ip] * st.gam[ip] * inv_q2;
        den = beta + bfac * cginc;
        float cpg2 = cginc / den;
        float cpg2_msq = -cpg2 / den * (beta_msq + bfac_msq * cginc);
        float cpg2_alf = ((1.0f - bfac * cpg2) / den) * (-2.0f * st.gam[ip] * inv_q2) * st.gam_a[ip];

        float dxi = st.x[ip] - st.x[i];
        float dyi = st.y[ip] - st.y[i];
        float dx = dxi * ca + dyi * sa;
        float dy = dyi * ca - dxi * sa;
        float dg = cpg2 - cpg1;

        float xmid = 0.5f * (st.x[ip] + st.x[i]) - st.xcmref;
        float ymid = 0.5f * (st.y[ip] + st.y[i]) - st.ycmref;
        float ax = xmid * ca + ymid * sa;
        float ay = ymid * ca - xmid * sa;
        float ag = 0.5f * (cpg2 + cpg1);

        float dx_alf = -dxi * sa + dyi * ca;
        float ag_alf = 0.5f * (cpg2_alf + cpg1_alf);
        float ag_msq = 0.5f * (cpg2_msq + cpg1_msq);

        cl  += dx * ag;
        cdp -= dy * ag;
        cm  -= dx * (ag * ax + dg * dx / 12.0f) + dy * (ag * ay + dg * dy / 12.0f);
        cl_alf += dx * ag_alf + ag * dx_alf;
        cl_msq += dx * ag_msq;

        cpg1 = cpg2;
        cpg1_alf = cpg2_alf;
        cpg1_msq = cpg2_msq;
    }

    st.cl = cl; st.cm = cm; st.cdp = cdp;
    st.cl_alf = cl_alf; st.cl_msq = cl_msq;
}

inline void cdcalc(SolverState& st) {
    float sa = std::sin(st.alfa), ca = std::cos(st.alfa);
    if (st.lvisc && st.lblini) {
        int nb2 = st.nbl[1];
        float thwake = st.thet[1][nb2];
        float urat = st.uedg[1][nb2] / st.qinf;
        float uewake = st.uedg[1][nb2] * (1.0f - st.tklam) / (1.0f - st.tklam * urat * urat);
        float shwake = st.dstr[1][nb2] / st.thet[1][nb2];
        st.cd = 2.0f * thwake * std::pow(uewake / st.qinf, 0.5f * (5.0f + shwake));
    } else {
        st.cd = 0.0f;
    }
    float cdf = 0.0f;
    float fac = 2.0f / (st.qinf * st.qinf);
    for (int is = 0; is < 2; ++is) {
        for (int ibl = 3; ibl <= st.iblte[is]; ++ibl) {
            int i = st.ipan[is][ibl];
            int im = st.ipan[is][ibl - 1];
            float dx = (st.x[i] - st.x[im]) * ca + (st.y[i] - st.y[im]) * sa;
            cdf += 0.5f * (st.tau[is][ibl] + st.tau[is][ibl - 1]) * dx * fac;
        }
    }
    st.cdf = cdf;
}

inline void qiset(SolverState& st) {
    st.cosa = std::cos(st.alfa);
    st.sina = std::sin(st.alfa);
    int ntot = st.n + st.nw;
    for (int i = 1; i <= ntot; ++i) {
        st.qinv[i]   =  st.cosa * st.qinvu[i][0] + st.sina * st.qinvu[i][1];
        st.qinv_a[i] = -st.sina * st.qinvu[i][0] + st.cosa * st.qinvu[i][1];
    }
}

inline void qvfue(SolverState& st) {
    for (int is = 0; is < 2; ++is) {
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            int i = st.ipan[is][ibl];
            st.qvis[i] = st.vti[is][ibl] * st.uedg[is][ibl];
        }
    }
}

inline void gamqv(SolverState& st) {
    for (int i = 1; i <= st.n; ++i) {
        st.gam[i] = st.qvis[i];
        st.gam_a[i] = st.qinv_a[i];
    }
}

inline void stfind(SolverState& st) {
    int n = st.n;
    int i = 1;
    bool found = false;
    for (; i <= n - 1; ++i) {
        if (st.gam[i] >= 0.0f && st.gam[i + 1] < 0.0f) { found = true; break; }
    }
    if (!found) i = n / 2;
    st.ist = i;
    float dgam = st.gam[i + 1] - st.gam[i];
    float ds = st.s[i + 1] - st.s[i];
    if (st.gam[i] < -st.gam[i + 1]) {
        st.sst = st.s[i] - ds * (st.gam[i] / dgam);
    } else {
        st.sst = st.s[i + 1] - ds * (st.gam[i + 1] / dgam);
    }
    if (st.sst <= st.s[i])     st.sst = st.s[i] + 1.0e-7f;
    if (st.sst >= st.s[i + 1]) st.sst = st.s[i + 1] - 1.0e-7f;
    st.sst_go = (st.sst - st.s[i + 1]) / dgam;
    st.sst_gp = (st.s[i] - st.sst) / dgam;
}

// Whether both sides, with the wake, fit the boundary layer arrays. XFOIL checks this in IBLPAN.
inline bool layers_fit(const SolverState& st) {
    return std::max(st.ist, st.n - st.ist) + 1 + st.nw <= IVX;
}

inline void iblpan(SolverState& st) {
    // Top side (is=0)
    int ibl = 1;
    for (int i = st.ist; i >= 1; --i) {
        ++ibl;
        st.ipan[0][ibl] = i;
        st.vti[0][ibl] = 1.0f;
    }
    st.iblte[0] = ibl;
    st.nbl[0] = ibl;

    // Bottom side + wake (is=1)
    ibl = 1;
    for (int i = st.ist + 1; i <= st.n; ++i) {
        ++ibl;
        st.ipan[1][ibl] = i;
        st.vti[1][ibl] = -1.0f;
    }
    st.iblte[1] = ibl;
    for (int iw = 1; iw <= st.nw; ++iw) {
        int i = st.n + iw;
        int iblw = st.iblte[1] + iw;
        st.ipan[1][iblw] = i;
        st.vti[1][iblw] = -1.0f;
    }
    st.nbl[1] = st.iblte[1] + st.nw;

    // Upper wake pointers
    for (int iw = 1; iw <= st.nw; ++iw) {
        st.ipan[0][st.iblte[0] + iw] = st.ipan[1][st.iblte[1] + iw];
        st.vti[0][st.iblte[0] + iw] = 1.0f;
    }
    st.lipan = true;
}

inline void xicalc(SolverState& st) {
    float xeps = 1.0e-7f * (st.s[st.n] - st.s[1]);
    st.xssi[0][1] = 0.0f;
    for (int ibl = 2; ibl <= st.iblte[0]; ++ibl) {
        int i = st.ipan[0][ibl];
        st.xssi[0][ibl] = std::max(st.sst - st.s[i], xeps);
    }
    st.xssi[1][1] = 0.0f;
    for (int ibl = 2; ibl <= st.iblte[1]; ++ibl) {
        int i = st.ipan[1][ibl];
        st.xssi[1][ibl] = std::max(st.s[i] - st.sst, xeps);
    }
    int ibl1 = st.iblte[0] + 1;
    st.xssi[0][ibl1] = st.xssi[0][ibl1 - 1];
    int ibl2 = st.iblte[1] + 1;
    st.xssi[1][ibl2] = st.xssi[1][ibl2 - 1];
    for (int ibl = st.iblte[1] + 2; ibl <= st.nbl[1]; ++ibl) {
        int i = st.ipan[1][ibl];
        float dx = st.x[i] - st.x[i - 1], dy = st.y[i] - st.y[i - 1];
        float dxssi = std::sqrt(dx * dx + dy * dy);
        int k1 = st.iblte[0] + (ibl - st.iblte[1]);
        st.xssi[0][k1] = st.xssi[0][k1 - 1] + dxssi;
        st.xssi[1][ibl] = st.xssi[1][ibl - 1] + dxssi;
    }

    const float telrat = 2.50f;
    float crosp = (st.xp[1] * st.yp[st.n] - st.yp[1] * st.xp[st.n])
                / std::sqrt((st.xp[1] * st.xp[1] + st.yp[1] * st.yp[1])
                          * (st.xp[st.n] * st.xp[st.n] + st.yp[st.n] * st.yp[st.n]));
    float dwdxte = crosp / std::sqrt(std::max(1.0e-12f, 1.0f - crosp * crosp));
    dwdxte = std::max(-3.0f / telrat, std::min(3.0f / telrat, dwdxte));
    float aa =  3.0f + telrat * dwdxte;
    float bb = -2.0f - telrat * dwdxte;

    if (st.sharp) {
        for (int iw = 1; iw <= st.nw; ++iw) st.wgap[iw] = 0.0f;
    } else {
        for (int iw = 1; iw <= st.nw; ++iw) {
            int ibl = st.iblte[1] + iw;
            float zn = 1.0f - (st.xssi[1][ibl] - st.xssi[1][st.iblte[1]]) / (telrat * st.ante);
            st.wgap[iw] = (zn >= 0.0f) ? (st.ante * (aa + bb * zn) * zn * zn) : 0.0f;
        }
    }
}

inline void iblsys(SolverState& st) {
    int iv = 0;
    for (int is = 0; is < 2; ++is) {
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            st.isys[is][ibl] = ++iv;
        }
    }
    st.nsys = iv;
}

inline void uicalc(SolverState& st) {
    for (int is = 0; is < 2; ++is) {
        st.uinv[is][1] = 0.0f;
        st.uinv_a[is][1] = 0.0f;
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            int i = st.ipan[is][ibl];
            st.uinv[is][ibl]   = st.vti[is][ibl] * st.qinv[i];
            st.uinv_a[is][ibl] = st.vti[is][ibl] * st.qinv_a[i];
        }
    }
}

inline void ueset(SolverState& st) {
    // Fast panel-order vector mass_signed[0..ntot-1] = VTI * MASS
    const int ntot = st.n + st.nw;
    alignas(64) float vm_s[IZX + 16];
    std::memset(vm_s, 0, pad16(ntot) * sizeof(float));
    for (int js = 0; js < 2; ++js) {
        for (int jbl = 2; jbl <= st.nbl[js]; ++jbl) {
            int j = st.ipan[js][jbl] - 1;
            vm_s[j] = st.vti[js][jbl] * st.mass[js][jbl];
        }
    }
    const float* dij = st.dij_ptr;
    const int ld = st.ld_dij;
    for (int is = 0; is < 2; ++is) {
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            int i = st.ipan[is][ibl] - 1;
            const float* drow = dij + i * ld;
            float sum = 0.0f;
            int j = 0;
#ifdef __AVX512F__
            __m512 acc = _mm512_setzero_ps();
            for (; j + 16 <= ntot; j += 16) {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(drow + j), _mm512_loadu_ps(vm_s + j), acc);
            }
            sum = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (; j + 8 <= ntot; j += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(drow + j), _mm256_loadu_ps(vm_s + j), acc);
            }
            sum = hsum256_ps(acc);
#endif
            for (; j < ntot; ++j) sum += drow[j] * vm_s[j];
            st.uedg[is][ibl] = st.uinv[is][ibl] - st.vti[is][ibl] * sum;
        }
    }
}

// Returns false when the stagnation point has moved so far that the layers do not fit.
inline bool stmove(SolverState& st) {
    int istold = st.ist;
    stfind(st);
    if (istold == st.ist) {
        xicalc(st);
    } else {
        if (!layers_fit(st)) return false;
        iblpan(st);
        uicalc(st);
        xicalc(st);
        iblsys(st);

        if (st.ist > istold) {
            int idif = st.ist - istold;
            st.itran[0] += idif;
            st.itran[1] -= idif;
            for (int ibl = st.nbl[0]; ibl >= idif + 2; --ibl) {
                st.ctau[0][ibl] = st.ctau[0][ibl - idif];
                st.thet[0][ibl] = st.thet[0][ibl - idif];
                st.dstr[0][ibl] = st.dstr[0][ibl - idif];
                st.uedg[0][ibl] = st.uedg[0][ibl - idif];
            }
            float dudx = st.uedg[0][idif + 2] / st.xssi[0][idif + 2];
            for (int ibl = idif + 1; ibl >= 2; --ibl) {
                st.ctau[0][ibl] = st.ctau[0][idif + 2];
                st.thet[0][ibl] = st.thet[0][idif + 2];
                st.dstr[0][ibl] = st.dstr[0][idif + 2];
                st.uedg[0][ibl] = dudx * st.xssi[0][ibl];
            }
            for (int ibl = 2; ibl <= st.nbl[1]; ++ibl) {
                st.ctau[1][ibl] = st.ctau[1][ibl + idif];
                st.thet[1][ibl] = st.thet[1][ibl + idif];
                st.dstr[1][ibl] = st.dstr[1][ibl + idif];
                st.uedg[1][ibl] = st.uedg[1][ibl + idif];
            }
        } else {
            int idif = istold - st.ist;
            st.itran[0] -= idif;
            st.itran[1] += idif;
            for (int ibl = st.nbl[1]; ibl >= idif + 2; --ibl) {
                st.ctau[1][ibl] = st.ctau[1][ibl - idif];
                st.thet[1][ibl] = st.thet[1][ibl - idif];
                st.dstr[1][ibl] = st.dstr[1][ibl - idif];
                st.uedg[1][ibl] = st.uedg[1][ibl - idif];
            }
            float dudx = st.uedg[1][idif + 2] / st.xssi[1][idif + 2];
            for (int ibl = idif + 1; ibl >= 2; --ibl) {
                st.ctau[1][ibl] = st.ctau[1][idif + 2];
                st.thet[1][ibl] = st.thet[1][idif + 2];
                st.dstr[1][ibl] = st.dstr[1][idif + 2];
                st.uedg[1][ibl] = dudx * st.xssi[1][ibl];
            }
            for (int ibl = 2; ibl <= st.nbl[0]; ++ibl) {
                st.ctau[0][ibl] = st.ctau[0][ibl + idif];
                st.thet[0][ibl] = st.thet[0][ibl + idif];
                st.dstr[0][ibl] = st.dstr[0][ibl + idif];
                st.uedg[0][ibl] = st.uedg[0][ibl + idif];
            }
        }

        const float ueps = 1.0e-7f;
        for (int is = 0; is < 2; ++is) {
            for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
                int i = st.ipan[is][ibl];
                if (st.uedg[is][ibl] <= ueps) {
                    st.uedg[is][ibl] = ueps;
                    st.qvis[i] = st.vti[is][ibl] * ueps;
                    st.gam[i]  = st.vti[is][ibl] * ueps;
                }
            }
        }
    }

    for (int is = 0; is < 2; ++is) {
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            st.mass[is][ibl] = st.dstr[is][ibl] * st.uedg[is][ibl];
        }
    }
    return true;
}

#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
