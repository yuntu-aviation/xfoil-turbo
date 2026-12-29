#pragma once
#include "xfoil_spline.hpp"
#include <fstream>
#include <sstream>
#include <cstdio>

namespace xfoil {

inline void lefind(float& sle, const float* x, const float* xp, const float* y, const float* yp, const float* s, int n) {
    float dseps = (s[n] - s[1]) * 1.0e-5f;
    float xte = 0.5f * (x[1] + x[n]);
    float yte = 0.5f * (y[1] + y[n]);

    int i = 3;
    for (; i <= n - 2; ++i) {
        float dxte = x[i] - xte;
        float dyte = y[i] - yte;
        float dx = x[i + 1] - x[i];
        float dy = y[i + 1] - y[i];
        if (dxte * dx + dyte * dy < 0.0f) break;
    }
    sle = s[i];
    if (s[i] == s[i - 1]) return;

    for (int iter = 1; iter <= 50; ++iter) {
        float xle  = seval(sle, x, xp, s, n);
        float yle  = seval(sle, y, yp, s, n);
        float dxds = deval(sle, x, xp, s, n);
        float dyds = deval(sle, y, yp, s, n);
        float dxdd = d2val(sle, x, xp, s, n);
        float dydd = d2val(sle, y, yp, s, n);

        float xchord = xle - xte;
        float ychord = yle - yte;
        float res  = xchord * dxds + ychord * dyds;
        float ress = dxds * dxds + dyds * dyds + xchord * dxdd + ychord * dydd;
        float dsle = -res / ress;
        float lim = 0.02f * std::fabs(xchord + ychord);
        dsle = std::max(-lim, std::min(lim, dsle));
        sle += dsle;
        if (std::fabs(dsle) < dseps) return;
    }
    sle = s[i];
}

inline void ncalc(const float* x, const float* y, const float* s, int n, float* xn, float* yn) {
    if (n <= 1) return;
    segspl(x, xn, s, n);
    segspl(y, yn, s, n);
    for (int i = 1; i <= n; ++i) {
        float sx = yn[i];
        float sy = -xn[i];
        float smod = std::sqrt(sx * sx + sy * sy);
        if (smod == 0.0f) {
            xn[i] = -1.0f;
            yn[i] = 0.0f;
        } else {
            xn[i] = sx / smod;
            yn[i] = sy / smod;
        }
    }
    for (int i = 1; i <= n - 1; ++i) {
        if (s[i] == s[i + 1]) {
            float sx = 0.5f * (xn[i] + xn[i + 1]);
            float sy = 0.5f * (yn[i] + yn[i + 1]);
            float smod = std::sqrt(sx * sx + sy * sy);
            if (smod == 0.0f) {
                xn[i] = xn[i + 1] = -1.0f;
                yn[i] = yn[i + 1] = 0.0f;
            } else {
                xn[i] = xn[i + 1] = sx / smod;
                yn[i] = yn[i + 1] = sy / smod;
            }
        }
    }
}

inline void apcalc(AirfoilData& af) {
    int n = af.n;
    for (int i = 1; i <= n - 1; ++i) {
        float sx = af.x[i + 1] - af.x[i];
        float sy = af.y[i + 1] - af.y[i];
        if (sx == 0.0f && sy == 0.0f) {
            af.apanel[i] = std::atan2(-af.ny[i], -af.nx[i]);
        } else {
            af.apanel[i] = std::atan2(sx, -sy);
        }
    }
    if (af.sharp) {
        af.apanel[n] = PI_F;
    } else {
        float sx = af.x[1] - af.x[n];
        float sy = af.y[1] - af.y[n];
        af.apanel[n] = std::atan2(-sx, sy) + PI_F;
    }
}

inline void tecalc(AirfoilData& af) {
    int n = af.n;
    float dxte = af.x[1] - af.x[n];
    float dyte = af.y[1] - af.y[n];
    float dxs = 0.5f * (-af.xp[1] + af.xp[n]);
    float dys = 0.5f * (-af.yp[1] + af.yp[n]);
    af.ante = dxs * dyte - dys * dxte;
    af.aste = dxs * dxte + dys * dyte;
    af.dste = std::sqrt(dxte * dxte + dyte * dyte);
    af.sharp = (af.dste < 0.0001f * af.chord);
}

inline void pangen(AirfoilData& af, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    if (nb < 2) {
        af.n = 0;
        return;
    }
    const int ipfac = 3;
    int n = pp.npan;

    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);

    // Each corner (double point) adds a node below, so leave room for them.
    int corners = 0;
    for (int ib = 1; ib < nb; ++ib) corners += af.sb[ib] == af.sb[ib + 1] && af.sb[ib] < af.sb[nb];
    if (n + corners > IQX) {
        n = std::max(20, IQX - corners);
        std::fprintf(stderr, "%d corners leave room for %d of the %d panel nodes requested.\n", corners, n, pp.npan);
    }

    float sbref = 0.5f * (af.sb[nb] - af.sb[1]);

    std::vector<float> w1(5 * IBX + 10, 0.0f);
    std::vector<float> w2(5 * IBX + 10, 0.0f);
    std::vector<float> w3(5 * IBX + 10, 0.0f);
    std::vector<float> w4(5 * IBX + 10, 0.0f);
    std::vector<float> w5(IBX + 10, 0.0f);
    std::vector<float> w6(IBX + 10, 0.0f);
    std::vector<float> snew(5 * IBX + 10, 0.0f);

    for (int i = 1; i <= nb; ++i) {
        w5[i] = std::fabs(curv(af.sb[i], af.xb, af.xbp, af.yb, af.ybp, af.sb, nb)) * sbref;
    }

    lefind(af.sble, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb);
    float cvle = std::fabs(curv(af.sble, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb)) * sbref;

    int ible = 0;
    for (int i = 1; i <= nb - 1; ++i) {
        if (af.sble == af.sb[i] && af.sble == af.sb[i + 1]) {
            ible = i;
            break;
        }
    }

    float xble = seval(af.sble, af.xb, af.xbp, af.sb, nb);
    float yble = seval(af.sble, af.yb, af.ybp, af.sb, nb);
    float xbte = 0.5f * (af.xb[1] + af.xb[nb]);
    float ybte = 0.5f * (af.yb[1] + af.yb[nb]);
    float chbsq = (xbte - xble) * (xbte - xble) + (ybte - yble) * (ybte - yble);

    const int nk = 3;
    float cvsum = 0.0f;
    for (int k = -nk; k <= nk; ++k) {
        float frac = static_cast<float>(k) / static_cast<float>(nk);
        float sbk = af.sble + frac * sbref / std::max(cvle, 20.0f);
        float cvk = std::fabs(curv(sbk, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb)) * sbref;
        cvsum += cvk;
    }
    float cvavg = cvsum / static_cast<float>(2 * nk + 1);
    if (ible != 0) cvavg = 10.0f;

    float cc = 6.0f * pp.cvpar;
    float cvte = cvavg * pp.cterat;
    w5[1] = cvte;
    w5[nb] = cvte;

    float smool = std::max(1.0f / std::max(cvavg, 20.0f), 0.25f / static_cast<float>(pp.npan / 2));
    float smoosq = (smool * sbref) * (smool * sbref);

    w2[1] = 1.0f;
    w3[1] = 0.0f;
    for (int i = 2; i <= nb - 1; ++i) {
        float dsm = af.sb[i] - af.sb[i - 1];
        float dsp = af.sb[i + 1] - af.sb[i];
        float dso = 0.5f * (af.sb[i + 1] - af.sb[i - 1]);
        if (dsm == 0.0f || dsp == 0.0f) {
            w1[i] = 0.0f;
            w2[i] = 1.0f;
            w3[i] = 0.0f;
        } else {
            w1[i] = smoosq * (-1.0f / dsm) / dso;
            w2[i] = smoosq * (1.0f / dsp + 1.0f / dsm) / dso + 1.0f;
            w3[i] = smoosq * (-1.0f / dsp) / dso;
        }
    }
    w1[nb] = 0.0f;
    w2[nb] = 1.0f;

    for (int i = 2; i <= nb - 1; ++i) {
        if (af.sb[i] == af.sble || i == ible || i == ible + 1) {
            w1[i] = 0.0f;
            w2[i] = 1.0f;
            w3[i] = 0.0f;
            w5[i] = cvle;
        } else if (af.sb[i - 1] < af.sble && af.sb[i] > af.sble) {
            float dsm = af.sb[i - 1] - af.sb[i - 2];
            float dsp = af.sble - af.sb[i - 1];
            float dso = 0.5f * (af.sble - af.sb[i - 2]);
            w1[i - 1] = smoosq * (-1.0f / dsm) / dso;
            w2[i - 1] = smoosq * (1.0f / dsp + 1.0f / dsm) / dso + 1.0f;
            w3[i - 1] = 0.0f;
            w5[i - 1] += smoosq * cvle / (dsp * dso);

            dsm = af.sb[i] - af.sble;
            dsp = af.sb[i + 1] - af.sb[i];
            dso = 0.5f * (af.sb[i + 1] - af.sble);
            w1[i] = 0.0f;
            w2[i] = smoosq * (1.0f / dsp + 1.0f / dsm) / dso + 1.0f;
            w3[i] = smoosq * (-1.0f / dsp) / dso;
            w5[i] += smoosq * cvle / (dsm * dso);
            break;
        }
    }

    for (int i = 2; i <= nb - 1; ++i) {
        float xoc = ((af.xb[i] - xble) * (xbte - xble) + (af.yb[i] - yble) * (ybte - yble)) / chbsq;
        if (af.sb[i] < af.sble) {
            if (xoc > pp.xsref1 && xoc < pp.xsref2) {
                w1[i] = 0.0f;
                w2[i] = 1.0f;
                w3[i] = 0.0f;
                w5[i] = cvle * pp.ctrrat;
            }
        } else {
            if (xoc > pp.xpref1 && xoc < pp.xpref2) {
                w1[i] = 0.0f;
                w2[i] = 1.0f;
                w3[i] = 0.0f;
                w5[i] = cvle * pp.ctrrat;
            }
        }
    }

    if (ible == 0) {
        trisol(w2.data(), w1.data(), w3.data(), w5.data(), nb);
    } else {
        trisol(w2.data(), w1.data(), w3.data(), w5.data(), ible);
        trisol(w2.data() + ible, w1.data() + ible, w3.data() + ible, w5.data() + ible, nb - ible);
    }

    float cvmax = 0.0f;
    for (int i = 1; i <= nb; ++i) cvmax = std::max(cvmax, std::fabs(w5[i]));
    for (int i = 1; i <= nb; ++i) w5[i] /= cvmax;

    segspl(w5.data(), w6.data(), af.sb, nb);

    int nn = ipfac * (n - 1) + 1;
    float rdste = 0.667f;
    float rtf = (rdste - 1.0f) * static_cast<float>(ipfac) + 1.0f;
    int nn1 = 0;

    if (ible == 0) {
        float dsavg = (af.sb[nb] - af.sb[1]) / (static_cast<float>(nn - 3) + 2.0f * rtf);
        snew[1] = af.sb[1];
        for (int i = 2; i <= nn - 1; ++i) {
            snew[i] = af.sb[1] + dsavg * (static_cast<float>(i - 2) + rtf);
        }
        snew[nn] = af.sb[nb];
    } else {
        int nfrac1 = std::max(1, (n * ible) / nb); // 0 would index before the array
        nn1 = ipfac * (nfrac1 - 1) + 1;
        float dsavg1 = (af.sble - af.sb[1]) / (static_cast<float>(nn1 - 2) + rtf);
        snew[1] = af.sb[1];
        for (int i = 2; i <= nn1; ++i) {
            snew[i] = af.sb[1] + dsavg1 * (static_cast<float>(i - 2) + rtf);
        }
        int nn2 = nn - nn1 + 1;
        float dsavg2 = (af.sb[nb] - af.sble) / (static_cast<float>(nn2 - 2) + rtf);
        for (int i = 2; i <= nn2 - 1; ++i) {
            snew[i - 1 + nn1] = af.sble + dsavg2 * (static_cast<float>(i - 2) + rtf);
        }
        snew[nn] = af.sb[nb];
    }

    for (int iter = 1; iter <= 20; ++iter) {
        float cv1 = seval(snew[1], w5.data(), w6.data(), af.sb, nb);
        float cv2 = seval(snew[2], w5.data(), w6.data(), af.sb, nb);
        float cvs1 = deval(snew[1], w5.data(), w6.data(), af.sb, nb);
        float cvs2 = deval(snew[2], w5.data(), w6.data(), af.sb, nb);

        float cavm = std::sqrt(cv1 * cv1 + cv2 * cv2);
        float cavm_s1 = (cavm == 0.0f) ? 0.0f : cvs1 * cv1 / cavm;
        float cavm_s2 = (cavm == 0.0f) ? 0.0f : cvs2 * cv2 / cavm;

        for (int i = 2; i <= nn - 1; ++i) {
            float dsm = snew[i] - snew[i - 1];
            float dsp = snew[i] - snew[i + 1];
            float cv3 = seval(snew[i + 1], w5.data(), w6.data(), af.sb, nb);
            float cvs3 = deval(snew[i + 1], w5.data(), w6.data(), af.sb, nb);

            float cavp = std::sqrt(cv3 * cv3 + cv2 * cv2);
            float cavp_s2 = (cavp == 0.0f) ? 0.0f : cvs2 * cv2 / cavp;
            float cavp_s3 = (cavp == 0.0f) ? 0.0f : cvs3 * cv3 / cavp;

            float fm = cc * cavm + 1.0f;
            float fp = cc * cavp + 1.0f;
            float rez = dsp * fp + dsm * fm;

            w1[i] = -fm + cc * dsm * cavm_s1;
            w2[i] = fp + fm + cc * (dsp * cavp_s2 + dsm * cavm_s2);
            w3[i] = -fp + cc * dsp * cavp_s3;
            w4[i] = -rez;

            cv1 = cv2; cv2 = cv3;
            cvs1 = cvs2; cvs2 = cvs3;
            cavm = cavp; cavm_s1 = cavp_s2; cavm_s2 = cavp_s3;
        }

        w2[1] = 1.0f; w3[1] = 0.0f; w4[1] = 0.0f;
        w1[nn] = 0.0f; w2[nn] = 1.0f; w4[nn] = 0.0f;

        if (rtf != 1.0f) {
            int i = 2;
            w4[i] = -((snew[i] - snew[i - 1]) + rtf * (snew[i] - snew[i + 1]));
            w1[i] = -1.0f; w2[i] = 1.0f + rtf; w3[i] = -rtf;

            i = nn - 1;
            w4[i] = -((snew[i] - snew[i + 1]) + rtf * (snew[i] - snew[i - 1]));
            w3[i] = -1.0f; w2[i] = 1.0f + rtf; w1[i] = -rtf;
        }
        if (ible != 0) {
            int i = nn1;
            w1[i] = 0.0f; w2[i] = 1.0f; w3[i] = 0.0f;
            w4[i] = af.sble - snew[i];
        }

        trisol(w2.data(), w1.data(), w3.data(), w4.data(), nn);

        float rlx = 1.0f;
        float dmax = 0.0f;
        for (int i = 1; i <= nn - 1; ++i) {
            float ds = snew[i + 1] - snew[i];
            float dds = w4[i + 1] - w4[i];
            float dsrat = 1.0f + rlx * dds / ds;
            if (dsrat > 4.0f) rlx = (4.0f - 1.0f) * ds / dds;
            if (dsrat < 0.2f) rlx = (0.2f - 1.0f) * ds / dds;
            dmax = std::max(std::fabs(w4[i]), dmax);
        }
        for (int i = 2; i <= nn - 1; ++i) {
            snew[i] += rlx * w4[i];
        }
        if (std::fabs(dmax) < 1.0e-3f) break;
    }

    for (int i = 1; i <= n; ++i) {
        int ind = ipfac * (i - 1) + 1;
        af.s[i] = snew[ind];
        af.x[i] = seval(snew[ind], af.xb, af.xbp, af.sb, nb);
        af.y[i] = seval(snew[ind], af.yb, af.ybp, af.sb, nb);
    }

    // Check for corners (double points) in buffer airfoil
    for (int ib = 1; ib <= nb - 1 && n < IQX; ++ib) {
        if (af.sb[ib] == af.sb[ib + 1]) {
            float xbcorn = af.xb[ib];
            float ybcorn = af.yb[ib];
            float sbcorn = af.sb[ib];
            for (int i = 1; i <= n; ++i) {
                if (af.s[i] <= sbcorn) continue;
                for (int j = n; j >= i; --j) {
                    af.x[j + 1] = af.x[j];
                    af.y[j + 1] = af.y[j];
                    af.s[j + 1] = af.s[j];
                }
                ++n;
                af.x[i] = xbcorn;
                af.y[i] = ybcorn;
                af.s[i] = sbcorn;
                if (i - 2 >= 1) {
                    af.s[i - 1] = 0.5f * (af.s[i] + af.s[i - 2]);
                    af.x[i - 1] = seval(af.s[i - 1], af.xb, af.xbp, af.sb, nb);
                    af.y[i - 1] = seval(af.s[i - 1], af.yb, af.ybp, af.sb, nb);
                }
                if (i + 2 <= n) {
                    af.s[i + 1] = 0.5f * (af.s[i] + af.s[i + 2]);
                    af.x[i + 1] = seval(af.s[i + 1], af.xb, af.xbp, af.sb, nb);
                    af.y[i + 1] = seval(af.s[i + 1], af.yb, af.ybp, af.sb, nb);
                }
                break;
            }
        }
    }

    af.n = n;
    scalc(af.x, af.y, af.s, n);
    segspl(af.x, af.xp, af.s, n);
    segspl(af.y, af.yp, af.s, n);
    lefind(af.sle, af.x, af.xp, af.y, af.yp, af.s, n);

    af.xle = seval(af.sle, af.x, af.xp, af.s, n);
    af.yle = seval(af.sle, af.y, af.yp, af.s, n);
    af.xte = 0.5f * (af.x[1] + af.x[n]);
    af.yte = 0.5f * (af.y[1] + af.y[n]);
    af.chord = std::sqrt((af.xte - af.xle) * (af.xte - af.xle) + (af.yte - af.yle) * (af.yte - af.yle));

    af.lgamu = false;
    af.lqaij = false;
    af.ladij = false;

    if (af.lbflap) {
        af.xof = af.xbf;
        af.yof = af.ybf;
        af.lflap = true;
    }

    tecalc(af);
    ncalc(af.x, af.y, af.s, n, af.nx, af.ny);
    apcalc(af);
}

inline bool generate_naca(AirfoilData& af, int ides, const PanelParams& pp = PanelParams{}) {
    const int nside = IQX / 3; // 166 matching Windows XFOIL 6.99
    std::vector<float> xx(nside + 2), yt(nside + 2), yc(nside + 2);
    const float an = 1.5f;
    const float anp = an + 1.0f;

    if (ides <= 9999) {
        int n4 = ides / 1000;
        int n3 = (ides - n4 * 1000) / 100;
        int n2 = (ides - n4 * 1000 - n3 * 100) / 10;
        int n1 = ides - n4 * 1000 - n3 * 100 - n2 * 10;
        float m = static_cast<float>(n4) / 100.0f;
        float p = static_cast<float>(n3) / 10.0f;
        float t = static_cast<float>(n2 * 10 + n1) / 100.0f;

        for (int i = 1; i <= nside; ++i) {
            float frac = static_cast<float>(i - 1) / static_cast<float>(nside - 1);
            if (i == nside) xx[i] = 1.0f;
            else xx[i] = 1.0f - anp * frac * std::pow(1.0f - frac, an) - std::pow(1.0f - frac, anp);

            float xi = xx[i];
            yt[i] = (0.29690f * std::sqrt(xi)
                   - 0.12600f * xi
                   - 0.35160f * xi * xi
                   + 0.28430f * xi * xi * xi
                   - 0.10150f * xi * xi * xi * xi) * t / 0.20f;
            if (xi < p) {
                yc[i] = (m / (p * p)) * (2.0f * p * xi - xi * xi);
            } else {
                yc[i] = (m / ((1.0f - p) * (1.0f - p))) * ((1.0f - 2.0f * p) + 2.0f * p * xi - xi * xi);
            }
        }
        char buf[32];
        std::snprintf(buf, sizeof(buf), "NACA %04d", ides);
        af.name = buf;
    } else if (ides <= 25099) {
        int n5 = ides / 10000;
        int n4 = (ides - n5 * 10000) / 1000;
        int n3 = (ides - n5 * 10000 - n4 * 1000) / 100;
        int n2 = (ides - n5 * 10000 - n4 * 1000 - n3 * 100) / 10;
        int n1 = ides - n5 * 10000 - n4 * 1000 - n3 * 100 - n2 * 10;
        int n543 = 100 * n5 + 10 * n4 + n3;
        float m = 0.0f, c = 0.0f, k21 = 0.0f;
        bool reflex = false;
        if      (n543 == 210) { m = 0.0580f; c = 361.4f; }
        else if (n543 == 220) { m = 0.1260f; c = 51.64f; }
        else if (n543 == 230) { m = 0.2025f; c = 15.957f; }
        else if (n543 == 240) { m = 0.2900f; c = 6.643f; }
        else if (n543 == 250) { m = 0.3910f; c = 3.230f; }
        // Standard NACA TR 537 reflexed 5-digit series (221..251)
        else if (n543 == 221) { m = 0.1300f; c = 51.990f; k21 = 0.000764f; reflex = true; }
        else if (n543 == 231) { m = 0.2170f; c = 15.793f; k21 = 0.00677f;  reflex = true; }
        else if (n543 == 241) { m = 0.3180f; c = 6.520f;  k21 = 0.0303f;   reflex = true; }
        else if (n543 == 251) { m = 0.4410f; c = 3.191f;  k21 = 0.1355f;   reflex = true; }
        else return false;

        float t = static_cast<float>(n2 * 10 + n1) / 100.0f;
        for (int i = 1; i <= nside; ++i) {
            float frac = static_cast<float>(i - 1) / static_cast<float>(nside - 1);
            if (i == nside) xx[i] = 1.0f;
            else xx[i] = 1.0f - anp * frac * std::pow(1.0f - frac, an) - std::pow(1.0f - frac, anp);

            float xi = xx[i];
            yt[i] = (0.29690f * std::sqrt(xi)
                   - 0.12600f * xi
                   - 0.35160f * xi * xi
                   + 0.28430f * xi * xi * xi
                   - 0.10150f * xi * xi * xi * xi) * t / 0.20f;
            if (!reflex) {
                if (xi < m) {
                    yc[i] = (c / 6.0f) * (xi * xi * xi - 3.0f * m * xi * xi + m * m * (3.0f - m) * xi);
                } else {
                    yc[i] = (c / 6.0f) * m * m * m * (1.0f - xi);
                }
            } else {
                float om = 1.0f - m;
                float om3 = om * om * om;
                float m3 = m * m * m;
                if (xi < m) {
                    float d = xi - m;
                    yc[i] = (c / 6.0f) * (d * d * d - k21 * om3 * xi - m3 * xi + m3);
                } else {
                    float d = xi - m;
                    yc[i] = (c / 6.0f) * (k21 * d * d * d - k21 * om3 * xi - m3 * xi + m3);
                }
            }
        }
        char buf[32];
        std::snprintf(buf, sizeof(buf), "NACA %05d", ides);
        af.name = buf;
    } else {
        return false;
    }

    int ib = 0;
    for (int i = nside; i >= 1; --i) {
        ++ib;
        af.xb[ib] = xx[i];
        af.yb[ib] = yc[i] + yt[i];
    }
    for (int i = 2; i <= nside; ++i) {
        ++ib;
        af.xb[ib] = xx[i];
        af.yb[ib] = yc[i] - yt[i];
    }
    af.nb = ib;
    af.xbf = 0.0f;
    af.ybf = 0.0f;
    af.lbflap = false;
    af.lflap = false;

    pangen(af, pp);
    return true;
}

inline bool load_airfoil_points(AirfoilData& af, const float* x_in, const float* y_in, int nb_in,
                                const std::string& name = "Custom", const PanelParams& pp = PanelParams{},
                                bool do_pane = true) {
    if (nb_in < 3 || nb_in > IBX) return false;
    af.name = name;
    af.nb = nb_in;
    for (int i = 1; i <= nb_in; ++i) {
        af.xb[i] = x_in[i - 1];
        af.yb[i] = y_in[i - 1];
    }
    // Ensure counterclockwise ordering
    float area = 0.0f;
    for (int i = 1; i <= af.nb; ++i) {
        int ip = (i == af.nb) ? 1 : i + 1;
        area += 0.5f * (af.yb[i] + af.yb[ip]) * (af.xb[i] - af.xb[ip]);
    }
    if (area < 0.0f) {
        for (int i = 1; i <= af.nb / 2; ++i) {
            std::swap(af.xb[i], af.xb[af.nb - i + 1]);
            std::swap(af.yb[i], af.yb[af.nb - i + 1]);
        }
    }
    af.xbf = 0.0f; af.ybf = 0.0f; af.lbflap = false; af.lflap = false;
    scalc(af.xb, af.yb, af.sb, af.nb);
    segspl(af.xb, af.xbp, af.sb, af.nb);
    segspl(af.yb, af.ybp, af.sb, af.nb);
    if (do_pane) {
        pangen(af, pp);
    } else if (af.nb > IQX) { // more points than panel nodes fit: XFOIL asks for PANE here
        std::fprintf(stderr, "%s has %d points, more than the %d panel limit. Paneling it with %d nodes.\n",
                     name.c_str(), af.nb, IQX, pp.npan);
        pangen(af, pp);
    } else {
        af.n = af.nb;
        for (int i = 1; i <= af.n; ++i) {
            af.x[i] = af.xb[i];
            af.y[i] = af.yb[i];
        }
        scalc(af.x, af.y, af.s, af.n);
        segspl(af.x, af.xp, af.s, af.n);
        segspl(af.y, af.yp, af.s, af.n);
        lefind(af.sle, af.x, af.xp, af.y, af.yp, af.s, af.n);
        af.xle = seval(af.sle, af.x, af.xp, af.s, af.n);
        af.yle = seval(af.sle, af.y, af.yp, af.s, af.n);
        af.xte = 0.5f * (af.x[1] + af.x[af.n]);
        af.yte = 0.5f * (af.y[1] + af.y[af.n]);
        af.chord = std::sqrt((af.xte - af.xle) * (af.xte - af.xle) + (af.yte - af.yle) * (af.yte - af.yle));
        af.lgamu = af.lqaij = af.ladij = false;
        tecalc(af);
        ncalc(af.x, af.y, af.s, af.n, af.nx, af.ny);
        apcalc(af);
    }
    return true;
}

// Load Selig or Lednicer airfoil .dat file (auto-detects format, handles UTF-8 BOM & commas)
inline bool load_airfoil_file(AirfoilData& af, const std::string& path,
                              const PanelParams& pp = PanelParams{}, bool do_pane = true) {
    std::ifstream ifs(path);
    if (!ifs) return false;

    std::string line, name = path;
    std::vector<std::vector<std::pair<float, float>>> groups;
    std::vector<std::pair<float, float>> cur_grp;
    bool first_nonempty = true;

    while (std::getline(ifs, line)) {
        if (first_nonempty && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t st = line.find_first_not_of(" \t");
        if (st == std::string::npos) {
            if (!cur_grp.empty()) {
                groups.push_back(std::move(cur_grp));
                cur_grp.clear();
            }
            continue;
        }
        std::string trimmed = line.substr(st);
        if (trimmed[0] == '#') continue;

        // Allow whitespace or comma separated coordinates
        std::string norm = trimmed;
        for (char& ch : norm) {
            if (ch == ',') ch = ' ';
        }
        std::istringstream iss(norm);
        float vx = 0.0f, vy = 0.0f;
        std::string trailing;
        bool is_pair = static_cast<bool>(iss >> vx >> vy) && !(iss >> trailing);
        if (is_pair) {
            cur_grp.emplace_back(vx, vy);
            first_nonempty = false;
        } else if (first_nonempty) {
            name = trimmed;
            first_nonempty = false;
        }
    }
    if (!cur_grp.empty()) groups.push_back(std::move(cur_grp));
    if (groups.empty()) return false;

    // Strip Lednicer count header (e.g. "65.  65." as a standalone pair or first line of first group)
    auto is_count_pair = [](const std::pair<float, float>& p) {
        return p.first >= 3.0f && p.second >= 3.0f &&
               std::fabs(p.first - std::round(p.first)) < 1e-4f &&
               std::fabs(p.second - std::round(p.second)) < 1e-4f;
    };
    if (groups.size() >= 2 && groups[0].size() == 1 && is_count_pair(groups[0][0])) {
        groups.erase(groups.begin());
    } else if (!groups[0].empty() && groups[0].size() > 1 && is_count_pair(groups[0][0])) {
        groups[0].erase(groups[0].begin());
    }

    std::vector<float> xv, yv;

    // Case 1: Blank-line-separated 2-group Lednicer format (upper 0->1, lower 0->1)
    bool handled_lednicer = false;
    if (groups.size() == 2 && groups[0].size() >= 3 && groups[1].size() >= 3) {
        const auto& g0 = groups[0];
        const auto& g1 = groups[1];
        bool g0_le_to_te = (g0.front().first < 0.15f && g0.back().first > 0.85f);
        bool g1_le_to_te = (g1.front().first < 0.15f && g1.back().first > 0.85f);
        if (g0_le_to_te && g1_le_to_te) {
            // Convert to Selig TE -> LE -> TE
            for (int i = static_cast<int>(g0.size()) - 1; i >= 0; --i) {
                xv.push_back(g0[i].first);
                yv.push_back(g0[i].second);
            }
            size_t start1 = 0;
            if (!xv.empty() &&
                std::fabs(g1[0].first - xv.back()) < 1e-6f &&
                std::fabs(g1[0].second - yv.back()) < 1e-6f) {
                start1 = 1;
            }
            for (size_t i = start1; i < g1.size(); ++i) {
                xv.push_back(g1[i].first);
                yv.push_back(g1[i].second);
            }
            handled_lednicer = true;
        }
    }

    if (!handled_lednicer) {
        // Flatten all points
        std::vector<std::pair<float, float>> all;
        for (const auto& g : groups) all.insert(all.end(), g.begin(), g.end());
        if (all.size() < 3) return false;

        // Case 2: Contiguous Lednicer (no blank line): starts near x=0, rises to ~1, jumps back to ~0, rises to ~1
        if (all.front().first < 0.15f && all.back().first > 0.85f) {
            int split_idx = -1;
            for (size_t i = 2; i + 2 < all.size(); ++i) {
                if (all[i - 1].first > 0.85f && all[i].first < 0.15f) {
                    split_idx = static_cast<int>(i);
                    break;
                }
            }
            if (split_idx > 0) {
                for (int i = split_idx - 1; i >= 0; --i) {
                    xv.push_back(all[i].first);
                    yv.push_back(all[i].second);
                }
                int start1 = split_idx;
                if (!xv.empty() &&
                    std::fabs(all[start1].first - xv.back()) < 1e-6f &&
                    std::fabs(all[start1].second - yv.back()) < 1e-6f) {
                    ++start1;
                }
                for (size_t i = static_cast<size_t>(start1); i < all.size(); ++i) {
                    xv.push_back(all[i].first);
                    yv.push_back(all[i].second);
                }
                handled_lednicer = true;
            }
        }

        // Case 3: Standard Selig format (TE -> LE -> TE)
        if (!handled_lednicer) {
            xv.reserve(all.size());
            yv.reserve(all.size());
            for (const auto& p : all) {
                xv.push_back(p.first);
                yv.push_back(p.second);
            }
        }
    }

    if (xv.size() < 3) return false;
    return load_airfoil_points(af, xv.data(), yv.data(), static_cast<int>(xv.size()), name, pp, do_pane);
}

// Exact port of SCHECK from xgeom.f
inline bool scheck(float* x, float* y, int& n, float stol = 0.2f) {
    if (stol > 0.3f) return false;
    bool lchange = false;
    bool restart = true;
    while (restart) {
        restart = false;
        for (int i = 2; i <= n - 2; ++i) {
            float dxm1 = x[i] - x[i - 1], dym1 = y[i] - y[i - 1];
            float dsm1 = std::sqrt(dxm1 * dxm1 + dym1 * dym1);
            float dxp1 = x[i + 1] - x[i], dyp1 = y[i + 1] - y[i];
            float dsp1 = std::sqrt(dxp1 * dxp1 + dyp1 * dyp1);
            float dxp2 = x[i + 2] - x[i + 1], dyp2 = y[i + 2] - y[i + 1];
            float dsp2 = std::sqrt(dxp2 * dxp2 + dyp2 * dyp2);
            if (dsp1 == 0.0f) continue;
            if (dsp1 < stol * dsm1 || dsp1 < stol * dsp2) {
                x[i] = 0.5f * (x[i] + x[i + 1]);
                y[i] = 0.5f * (y[i] + y[i + 1]);
                for (int l = i + 1; l <= n - 1; ++l) {
                    x[l] = x[l + 1];
                    y[l] = y[l + 1];
                }
                --n;
                lchange = true;
                restart = true;
                break;
            }
        }
    }
    return lchange;
}

// Helper for FLAP: point-in-polygon (INSIDE from xgeom.f)
inline bool inside_airfoil(const float* x, const float* y, int n, float xf, float yf) {
    float angle = 0.0f;
    for (int i = 1; i <= n; ++i) {
        int ip = (i == n) ? 1 : i + 1;
        float xb1 = x[i] - xf, yb1 = y[i] - yf;
        float xb2 = x[ip] - xf, yb2 = y[ip] - yf;
        float dif = (xb1 * xb1 + yb1 * yb1) * (xb2 * xb2 + yb2 * yb2);
        if (dif == 0.0f) return true;
        angle += (xb1 * yb2 - yb1 * xb2) / std::sqrt(dif);
    }
    return std::fabs(angle) > 1.0f;
}

// Exact port of SSS from xgeom.f
inline void flap_sss(float ss, float& s1, float& s2, float del, float xbf, float ybf,
                     const float* x, const float* xp, const float* y, const float* yp, const float* s, int n, int iside) {
    const float eps = 1.0e-5f;
    float stot = std::fabs(s[n] - s[1]);
    float sind = std::sin(0.5f * std::fabs(del));
    float ssgn = (iside == 1) ? -1.0f : 1.0f;

    float sx0 = seval(ss, x, xp, s, n) - xbf;
    float sy0 = seval(ss, y, yp, s, n) - ybf;
    float rsq = sx0 * sx0 + sy0 * sy0;
    s1 = ss - (sind * std::sqrt(rsq) + eps * stot) * ssgn;
    s2 = ss + (sind * std::sqrt(rsq) + eps * stot) * ssgn;

    bool conv = false;
    for (int iter = 1; iter <= 10; ++iter) {
        float x1 = seval(s1, x, xp, s, n), x1p = deval(s1, x, xp, s, n);
        float y1 = seval(s1, y, yp, s, n), y1p = deval(s1, y, yp, s, n);
        float x2 = seval(s2, x, xp, s, n), x2p = deval(s2, x, xp, s, n);
        float y2 = seval(s2, y, yp, s, n), y2p = deval(s2, y, yp, s, n);

        float r1sq = (x1 - xbf) * (x1 - xbf) + (y1 - ybf) * (y1 - ybf);
        float r2sq = (x2 - xbf) * (x2 - xbf) + (y2 - ybf) * (y2 - ybf);
        float r1 = std::sqrt(r1sq), r2 = std::sqrt(r2sq);
        float rrsq = (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
        float rr = std::sqrt(rrsq);

        if (r1 <= eps * stot || r2 <= eps * stot) {
            s1 = ss; s2 = ss; return;
        }
        float r1_s1 = (x1p * (x1 - xbf) + y1p * (y1 - ybf)) / r1;
        float r2_s2 = (x2p * (x2 - xbf) + y2p * (y2 - ybf)) / r2;

        float rs1, a11, a12, rs2, a21, a22;
        if (sind > 0.01f) {
            if (rr == 0.0f) return;
            float rr_s1 = (x1p * (x1 - x2) + y1p * (y1 - y2)) / rr;
            float rr_s2 = -(x2p * (x1 - x2) + y2p * (y1 - y2)) / rr;
            float dot = (xbf - x1) * (x2 - x1) + (ybf - y1) * (y2 - y1);
            rs1 = dot / rr - sind * r1;
            a11 = ((xbf - x1) * (-x1p) + (ybf - y1) * (-y1p)) / rr
                + ((-x1p) * (x2 - x1) + (-y1p) * (y2 - y1)) / rr
                - dot * rr_s1 / rrsq - sind * r1_s1;
            a12 = ((xbf - x1) * x2p + (ybf - y1) * y2p) / rr
                - dot * rr_s2 / rrsq;
            rs2 = r1 - r2;
            a21 = r1_s1;
            a22 = -r2_s2;
        } else {
            rs1 = (r1 + r2) * sind + (s1 - s2) * ssgn;
            a11 = r1_s1 * sind + ssgn;
            a12 = r2_s2 * sind - ssgn;
            float x1pp = d2val(s1, x, xp, s, n), y1pp = d2val(s1, y, yp, s, n);
            float x2pp = d2val(s2, x, xp, s, n), y2pp = d2val(s2, y, yp, s, n);
            float xtot = x1 + x2 - 2.0f * xbf;
            float ytot = y1 + y2 - 2.0f * ybf;
            rs2 = xtot * (x1p + x2p) + ytot * (y1p + y2p);
            a21 = x1p * (x1p + x2p) + y1p * (y1p + y2p) + xtot * x1pp + ytot * y1pp;
            a22 = x2p * (x1p + x2p) + y2p * (y1p + y2p) + xtot * x2pp + ytot * y2pp;
        }
        float det = a11 * a22 - a12 * a21;
        float ds1 = -(rs1 * a22 - a12 * rs2) / det;
        float ds2 = -(a11 * rs2 - rs1 * a21) / det;
        ds1 = std::max(-0.01f * stot, std::min(0.01f * stot, ds1));
        ds2 = std::max(-0.01f * stot, std::min(0.01f * stot, ds2));
        s1 += ds1;
        s2 += ds2;
        if (std::fabs(ds1) + std::fabs(ds2) < eps * stot) { conv = true; break; }
    }
    if (!conv) { s1 = ss; s2 = ss; }
    if (del == 0.0f) { s1 = 0.5f * (s1 + s2); s2 = s1; }
}

// Exact port of GDES FLAP (deflects buffer airfoil and repanels if requested)
// Returns false, with the airfoil unchanged, when the new points would not fit.
inline bool gdes_flap(AirfoilData& af, float xhinge, float yhinge, float deg_down,
                      bool repanel = true, const PanelParams& pp = PanelParams{}) {
    int& nb = af.nb;
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);

    float xbf = xhinge, ybf = yhinge;
    float tops = af.sb[1] + (af.xb[1] - xbf);
    float bots = af.sb[nb] - (af.xb[nb] - xbf);
    sinvrt(tops, xbf, af.xb, af.xbp, af.sb, nb);
    sinvrt(bots, xbf, af.xb, af.xbp, af.sb, nb);

    float rdef = deg_down * DTOR_F;
    if (rdef == 0.0f) return true;

    bool insid = inside_airfoil(af.xb, af.yb, nb, xbf, ybf);
    float atop = 0.0f, abot = 0.0f;
    if (insid) {
        atop = std::max(0.0f, -rdef);
        abot = std::max(0.0f,  rdef);
    } else {
        float chx = deval(bots, af.xb, af.xbp, af.sb, nb) - deval(tops, af.xb, af.xbp, af.sb, nb);
        float chy = deval(bots, af.yb, af.ybp, af.sb, nb) - deval(tops, af.yb, af.ybp, af.sb, nb);
        float fvx = seval(bots, af.xb, af.xbp, af.sb, nb) + seval(tops, af.xb, af.xbp, af.sb, nb);
        float fvy = seval(bots, af.yb, af.ybp, af.sb, nb) + seval(tops, af.yb, af.ybp, af.sb, nb);
        float crsp = chx * (ybf - 0.5f * fvy) - chy * (xbf - 0.5f * fvx);
        if (crsp > 0.0f) { atop = std::max(0.0f, rdef); abot = std::max(0.0f, rdef); }
        else             { atop = std::max(0.0f, -rdef); abot = std::max(0.0f, -rdef); }
    }

    float st1, st2, sb1, sb2;
    flap_sss(tops, st1, st2, atop, xbf, ybf, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb, 1);
    flap_sss(bots, sb1, sb2, abot, xbf, ybf, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb, 2);

    float xt1 = seval(st1, af.xb, af.xbp, af.sb, nb), yt1 = seval(st1, af.yb, af.ybp, af.sb, nb);
    float xb1 = seval(sb1, af.xb, af.xbp, af.sb, nb), yb1 = seval(sb1, af.yb, af.ybp, af.sb, nb);

    int it1 = 1, it2 = 1, ib1 = nb, ib2 = nb;
    for (int i = 1; i <= nb - 1; ++i) {
        if (af.sb[i] <= st1 && af.sb[i + 1] >  st1) it1 = i + 1;
        if (af.sb[i] <  st2 && af.sb[i + 1] >= st2) it2 = i;
        if (af.sb[i] <= sb1 && af.sb[i + 1] >  sb1) ib1 = i;
        if (af.sb[i] <  sb2 && af.sb[i + 1] >= sb2) ib2 = i + 1;
    }

    float dsavg = (af.sb[nb] - af.sb[1]) / static_cast<float>(nb - 1);
    const float sfrac = 0.33333f;

    float xt1new = 0, yt1new = 0, xt2new = 0, yt2new = 0;
    float xb1new = 0, yb1new = 0, xb2new = 0, yb2new = 0;
    bool lt1new = false, lt2new = false, lb1new = false, lb2new = false;

    if (atop != 0.0f) {
        float st1p = st1 + sfrac * (af.sb[it1] - st1);
        float st1q = st1 + sfrac * (af.sb[it1 + 1] - st1);
        if (af.sb[it1] < st1q) {
            xt1new = seval(st1q, af.xb, af.xbp, af.sb, nb);
            yt1new = seval(st1q, af.yb, af.ybp, af.sb, nb);
            lt1new = false;
        } else {
            xt1new = seval(st1p, af.xb, af.xbp, af.sb, nb);
            yt1new = seval(st1p, af.yb, af.ybp, af.sb, nb);
            lt1new = true;
        }
        float st2p = st2 + sfrac * (af.sb[it2] - st2);
        int it2q = std::max(it2 - 1, 1);
        float st2q = st2 + sfrac * (af.sb[it2q] - st2);
        if (af.sb[it2] > st2q) {
            xt2new = seval(st2q, af.xb, af.xbp, af.sb, nb);
            yt2new = seval(st2q, af.yb, af.ybp, af.sb, nb);
            lt2new = false;
        } else {
            xt2new = seval(st2p, af.xb, af.xbp, af.sb, nb);
            yt2new = seval(st2p, af.yb, af.ybp, af.sb, nb);
            lt2new = true;
        }
    }
    if (abot != 0.0f) {
        float sb1p = sb1 + sfrac * (af.sb[ib1] - sb1);
        float sb1q = sb1 + sfrac * (af.sb[ib1 - 1] - sb1);
        if (af.sb[ib1] > sb1q) {
            xb1new = seval(sb1q, af.xb, af.xbp, af.sb, nb);
            yb1new = seval(sb1q, af.yb, af.ybp, af.sb, nb);
            lb1new = false;
        } else {
            xb1new = seval(sb1p, af.xb, af.xbp, af.sb, nb);
            yb1new = seval(sb1p, af.yb, af.ybp, af.sb, nb);
            lb1new = true;
        }
        float sb2p = sb2 + sfrac * (af.sb[ib2] - sb2);
        int ib2q = std::min(ib2 + 1, nb);
        float sb2q = sb2 + sfrac * (af.sb[ib2q] - sb2);
        if (af.sb[ib2] < sb2q) {
            xb2new = seval(sb2q, af.xb, af.xbp, af.sb, nb);
            yb2new = seval(sb2q, af.yb, af.ybp, af.sb, nb);
            lb2new = false;
        } else {
            xb2new = seval(sb2p, af.xb, af.xbp, af.sb, nb);
            yb2new = seval(sb2p, af.yb, af.ybp, af.sb, nb);
            lb2new = true;
        }
    }

    // Count the points before anything moves. A hinge far outside the airfoil asks for very many.
    auto arc_points = [&](float x, float y) {
        const float dsnew = std::fabs(rdef) * std::sqrt((x - xbf) * (x - xbf) + (y - ybf) * (y - ybf));
        return 1.5f * dsnew / dsavg + 1.0f;
    };
    const float added = (atop == 0.0f ? arc_points(xt1, yt1) : 3.0f) + (abot == 0.0f ? arc_points(xb1, yb1) : 3.0f);
    const int removed = std::max(it1 - it2 - 1, 0) + std::max(ib2 - ib1 - 1, 0);
    if (!(static_cast<float>(nb - removed) + added <= static_cast<float>(IBX))) return false; // also when not a number

    float sind = std::sin(rdef), cosd = std::cos(rdef);
    for (int i = 1; i <= nb; ++i) {
        if (i >= it1 && i <= ib1) continue;
        float xbar = af.xb[i] - xbf;
        float ybar = af.yb[i] - ybf;
        af.xb[i] = xbf + xbar * cosd + ybar * sind;
        af.yb[i] = ybf - xbar * sind + ybar * cosd;
    }

    int idif = it1 - it2 - 1;
    if (idif > 0) {
        nb -= idif; it1 -= idif; ib1 -= idif; ib2 -= idif;
        for (int i = it2 + 1; i <= nb; ++i) {
            af.sb[i] = af.sb[i + idif];
            af.xb[i] = af.xb[i + idif];
            af.yb[i] = af.yb[i + idif];
        }
    }
    idif = ib2 - ib1 - 1;
    if (idif > 0) {
        nb -= idif; ib2 -= idif;
        for (int i = ib1 + 1; i <= nb; ++i) {
            af.sb[i] = af.sb[i + idif];
            af.xb[i] = af.xb[i + idif];
            af.yb[i] = af.yb[i + idif];
        }
    }

    if (atop == 0.0f) {
        float dsnew = std::fabs(rdef) * std::sqrt((xt1 - xbf) * (xt1 - xbf) + (yt1 - ybf) * (yt1 - ybf));
        int npadd = static_cast<int>(1.5f * dsnew / dsavg + 1.0f);
        if (npadd > 0) {
            nb += npadd; it1 += npadd; ib1 += npadd; ib2 += npadd;
            for (int i = nb; i >= it1; --i) { af.xb[i] = af.xb[i - npadd]; af.yb[i] = af.yb[i - npadd]; }
            float dang = rdef / static_cast<float>(npadd);
            float xbar = xt1 - xbf, ybar = yt1 - ybf;
            for (int ip = 1; ip <= npadd; ++ip) {
                float ang = dang * (static_cast<float>(ip) - 0.5f);
                float ca = std::cos(ang), sa = std::sin(ang);
                af.xb[it1 - ip] = xbf + xbar * ca + ybar * sa;
                af.yb[it1 - ip] = ybf - xbar * sa + ybar * ca;
            }
        }
    } else {
        int npadd = 1 + (lt2new ? 1 : 0) + (lt1new ? 1 : 0);
        nb += npadd; it1 += npadd; ib1 += npadd; ib2 += npadd;
        for (int i = nb; i >= it1; --i) { af.xb[i] = af.xb[i - npadd]; af.yb[i] = af.yb[i - npadd]; }
        if (lt1new) {
            af.xb[it1 - 1] = xt1new; af.yb[it1 - 1] = yt1new;
            af.xb[it1 - 2] = xt1;    af.yb[it1 - 2] = yt1;
        } else {
            af.xb[it1] = xt1new;     af.yb[it1] = yt1new;
            af.xb[it1 - 1] = xt1;    af.yb[it1 - 1] = yt1;
        }
        float xbar = xt2new - xbf, ybar = yt2new - ybf;
        if (lt2new) {
            af.xb[it2 + 1] = xbf + xbar * cosd + ybar * sind;
            af.yb[it2 + 1] = ybf - xbar * sind + ybar * cosd;
        } else {
            af.xb[it2] = xbf + xbar * cosd + ybar * sind;
            af.yb[it2] = ybf - xbar * sind + ybar * cosd;
        }
    }

    if (abot == 0.0f) {
        float dsnew = std::fabs(rdef) * std::sqrt((xb1 - xbf) * (xb1 - xbf) + (yb1 - ybf) * (yb1 - ybf));
        int npadd = static_cast<int>(1.5f * dsnew / dsavg + 1.0f);
        if (npadd > 0) {
            nb += npadd; ib2 += npadd;
            for (int i = nb; i >= ib2; --i) { af.xb[i] = af.xb[i - npadd]; af.yb[i] = af.yb[i - npadd]; }
            float dang = rdef / static_cast<float>(npadd);
            float xbar = xb1 - xbf, ybar = yb1 - ybf;
            for (int ip = 1; ip <= npadd; ++ip) {
                float ang = dang * (static_cast<float>(ip) - 0.5f);
                float ca = std::cos(ang), sa = std::sin(ang);
                af.xb[ib1 + ip] = xbf + xbar * ca + ybar * sa;
                af.yb[ib1 + ip] = ybf - xbar * sa + ybar * ca;
            }
        }
    } else {
        int npadd = 1 + (lb2new ? 1 : 0) + (lb1new ? 1 : 0);
        nb += npadd; ib2 += npadd;
        for (int i = nb; i >= ib2; --i) { af.xb[i] = af.xb[i - npadd]; af.yb[i] = af.yb[i - npadd]; }
        if (lb1new) {
            af.xb[ib1 + 1] = xb1new; af.yb[ib1 + 1] = yb1new;
            af.xb[ib1 + 2] = xb1;    af.yb[ib1 + 2] = yb1;
        } else {
            af.xb[ib1] = xb1new;     af.yb[ib1] = yb1new;
            af.xb[ib1 + 1] = xb1;    af.yb[ib1 + 1] = yb1;
        }
        float xbar = xb2new - xbf, ybar = yb2new - ybf;
        if (lb2new) {
            af.xb[ib2 - 1] = xbf + xbar * cosd + ybar * sind;
            af.yb[ib2 - 1] = ybf - xbar * sind + ybar * cosd;
        } else {
            af.xb[ib2] = xbf + xbar * cosd + ybar * sind;
            af.yb[ib2] = ybf - xbar * sind + ybar * cosd;
        }
    }

    scheck(af.xb, af.yb, nb, 0.2f);
    af.xbf = xbf; af.ybf = ybf; af.lbflap = true;
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    if (repanel) pangen(af, pp);
    return true;
}

// Modify trailing edge gap (GDES TGAP)
inline void gdes_tgap(AirfoilData& af, float doc, float blend_dist = 0.8f,
                      bool repanel = true, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    scalc(af.xb, af.yb, af.sb, nb);
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);
    lefind(af.sble, af.xb, af.xbp, af.yb, af.ybp, af.sb, nb);

    float xle = seval(af.sble, af.xb, af.xbp, af.sb, nb);
    float yle = seval(af.sble, af.yb, af.ybp, af.sb, nb);
    float xte = 0.5f * (af.xb[1] + af.xb[nb]);
    float yte = 0.5f * (af.yb[1] + af.yb[nb]);
    float chord = std::sqrt((xte - xle) * (xte - xle) + (yte - yle) * (yte - yle));
    float dxn = -(yte - yle) / chord;
    float dyn =  (xte - xle) / chord;
    float dgap = doc * chord - ((af.xb[1] - af.xb[nb]) * dxn + (af.yb[1] - af.yb[nb]) * dyn);

    float b = std::max(0.01f, std::min(1.0f, blend_dist));
    for (int i = 1; i <= nb; ++i) {
        float xoc = ((af.xb[i] - xle) * (xte - xle) + (af.yb[i] - yle) * (yte - yle)) / (chord * chord);
        float arg = std::min(std::max((1.0f - xoc) * (1.0f / b - 1.0f), 0.0f), 15.0f);
        float tfac = xoc * std::exp(-arg);
        float sgn = (af.sb[i] < af.sble) ? 0.5f : -0.5f;
        af.xb[i] += sgn * dgap * tfac * dxn;
        af.yb[i] += sgn * dgap * tfac * dyn;
    }
    if (repanel) pangen(af, pp);
}

// Exact port of GDES CADD / AREFINE from xgdes.f / xgeom.f
// Adds buffer points 1/3 segment before & after corners exceeding atol_deg within [x1, x2].
inline int gdes_cadd(AirfoilData& af, float atol_deg = -1.0f, int ispl = 1,
                     float x1 = -1e9f, float x2 = 1e9f,
                     bool repanel = false, const PanelParams& pp = PanelParams{}) {
    int nb = af.nb;
    if (nb < 3) return 0;

    float xbmin = af.xb[1], xbmax = af.xb[1];
    float amax = 0.0f;
    for (int i = 1; i <= nb; ++i) {
        xbmin = std::min(xbmin, af.xb[i]);
        xbmax = std::max(xbmax, af.xb[i]);
    }
    for (int i = 2; i <= nb - 1; ++i) {
        float dxm = af.xb[i] - af.xb[i - 1], dym = af.yb[i] - af.yb[i - 1];
        float dxp = af.xb[i + 1] - af.xb[i], dyp = af.yb[i + 1] - af.yb[i];
        float crsp = dxm * dyp - dym * dxp;
        float dotp = dxm * dxp + dym * dyp;
        float aseg = (crsp == 0.0f && dotp == 0.0f) ? 0.0f : std::atan2(crsp, dotp);
        amax = std::max(amax, std::fabs(aseg) / DTOR_F);
    }
    if (atol_deg < 0.0f) atol_deg = 0.5f * amax;
    if (x1 < -1e8f) x1 = xbmin - 0.1f * (xbmax - xbmin);
    if (x2 >  1e8f) x2 = xbmax + 0.1f * (xbmax - xbmin);

    if (ispl == 1) {
        af.sb[1] = 0.0f;
        for (int i = 2; i <= nb; ++i) {
            if (af.xb[i] == af.xb[i - 1] && af.yb[i] == af.yb[i - 1]) af.sb[i] = af.sb[i - 1];
            else af.sb[i] = af.sb[i - 1] + 1.0f;
        }
    } else {
        scalc(af.xb, af.yb, af.sb, nb);
    }
    segspl(af.xb, af.xbp, af.sb, nb);
    segspl(af.yb, af.ybp, af.sb, nb);

    float atolr = atol_deg * 3.14159f / 180.0f;
    std::vector<float> xnew(IBX + 2), ynew(IBX + 2);
    int k = 1;
    xnew[k] = af.xb[1];
    ynew[k] = af.yb[1];

    for (int i = 2; i <= nb - 1; ++i) {
        float dxm = af.xb[i] - af.xb[i - 1], dym = af.yb[i] - af.yb[i - 1];
        float dxp = af.xb[i + 1] - af.xb[i], dyp = af.yb[i + 1] - af.yb[i];
        float crsp = dxm * dyp - dym * dxp;
        float dotp = dxm * dxp + dym * dyp;
        float aseg = (crsp == 0.0f && dotp == 0.0f) ? 0.0f : std::atan2(crsp, dotp);
        bool lref = std::fabs(aseg) > atolr;

        if (lref) {
            float smid = af.sb[i] - 0.3333f * (af.sb[i] - af.sb[i - 1]);
            float xk = seval(smid, af.xb, af.xbp, af.sb, nb);
            float yk = seval(smid, af.yb, af.ybp, af.sb, nb);
            if (xk >= x1 && xk <= x2) {
                if (++k > IBX) return 0;
                xnew[k] = xk; ynew[k] = yk;
            }
        }
        if (++k > IBX) return 0;
        xnew[k] = af.xb[i]; ynew[k] = af.yb[i];
        if (lref) {
            float smid = af.sb[i] + 0.3333f * (af.sb[i + 1] - af.sb[i]);
            float xk = seval(smid, af.xb, af.xbp, af.sb, nb);
            float yk = seval(smid, af.yb, af.ybp, af.sb, nb);
            if (xk >= x1 && xk <= x2) {
                if (++k > IBX) return 0;
                xnew[k] = xk; ynew[k] = yk;
            }
        }
    }
    if (++k > IBX) return 0;
    xnew[k] = af.xb[nb];
    ynew[k] = af.yb[nb];

    int added = k - nb;
    af.nb = k;
    for (int i = 1; i <= k; ++i) {
        af.xb[i] = xnew[i];
        af.yb[i] = ynew[i];
    }
    scalc(af.xb, af.yb, af.sb, af.nb);
    segspl(af.xb, af.xbp, af.sb, af.nb);
    segspl(af.yb, af.ybp, af.sb, af.nb);
    af.lgamu = af.lqaij = af.ladij = false;
    if (repanel) pangen(af, pp);
    return added;
}

} // namespace xfoil
