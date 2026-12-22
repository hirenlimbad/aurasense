#include <math.h>
#include <stddef.h>

#define MAX_COMP 256
#define MAX_GRP  32

static void compute_unifac_gammas(
    int n_comp,
    int n_grp,
    const double *x_in,
    const double *r_i,
    const double *q_i,
    const double *l_i,
    const double *nu,
    const double *psi,
    const double *ln_gamma_pure,
    const double *Q_K,
    double z,
    double *gamma_out
) {
    if (n_comp <= 1) {
        if (n_comp == 1) gamma_out[0] = 1.0;
        return;
    }

    double x[MAX_COMP];
    double x_sum = 0.0;
    for (int i = 0; i < n_comp; ++i) {
        double v = x_in[i] > 0.0 ? x_in[i] : 0.0;
        x[i] = v;
        x_sum += v;
    }
    if (x_sum <= 1e-12) {
        for (int i = 0; i < n_comp; ++i) gamma_out[i] = 1.0;
        return;
    }
    double inv_x_sum = 1.0 / x_sum;
    for (int i = 0; i < n_comp; ++i) x[i] *= inv_x_sum;

    double xr_sum = 1e-12;
    double xq_sum = 1e-12;
    double xl_sum = 0.0;
    for (int i = 0; i < n_comp; ++i) {
        xr_sum += x[i] * r_i[i];
        xq_sum += x[i] * q_i[i];
        xl_sum += x[i] * l_i[i];
    }

    double mix_counts[MAX_GRP];
    double tot_g = 0.0;
    for (int g = 0; g < n_grp; ++g) {
        double s = 0.0;
        for (int i = 0; i < n_comp; ++i) {
            s += x[i] * nu[i * n_grp + g];
        }
        mix_counts[g] = s;
        tot_g += s;
    }

    double ln_Gamma_mix[MAX_GRP];
    if (tot_g <= 1e-12) {
        for (int g = 0; g < n_grp; ++g) ln_Gamma_mix[g] = 0.0;
    } else {
        double X_m[MAX_GRP];
        double denom = 1e-12;
        double inv_tot_g = 1.0 / tot_g;
        for (int g = 0; g < n_grp; ++g) {
            X_m[g] = mix_counts[g] * inv_tot_g;
            denom += X_m[g] * Q_K[g];
        }
        double theta_m[MAX_GRP];
        double inv_denom = 1.0 / denom;
        for (int g = 0; g < n_grp; ++g) {
            theta_m[g] = (X_m[g] * Q_K[g]) * inv_denom;
        }
        double theta_psi[MAX_GRP];
        for (int k = 0; k < n_grp; ++k) {
            double s = 0.0;
            for (int m = 0; m < n_grp; ++m) {
                s += theta_m[m] * psi[m * n_grp + k];
            }
            theta_psi[k] = s;
        }
        double ratio[MAX_GRP];
        for (int m = 0; m < n_grp; ++m) {
            ratio[m] = theta_m[m] / (theta_psi[m] + 1e-12);
        }
        for (int k = 0; k < n_grp; ++k) {
            double term2 = 0.0;
            for (int m = 0; m < n_grp; ++m) {
                term2 += psi[k * n_grp + m] * ratio[m];
            }
            ln_Gamma_mix[k] = Q_K[k] * (1.0 - log(theta_psi[k] + 1e-12) - term2);
        }
    }

    double half_z = 0.5 * z;
    for (int i = 0; i < n_comp; ++i) {
        double phi_over_x = r_i[i] / xr_sum;
        double theta_over_x = q_i[i] / xq_sum;
        double theta_over_phi = theta_over_x / (phi_over_x + 1e-12);
        double ln_gamma_c = log(phi_over_x + 1e-12)
            + half_z * q_i[i] * log(theta_over_phi + 1e-12)
            + l_i[i]
            - phi_over_x * xl_sum;

        double ln_gamma_r = 0.0;
        const double *nu_i = nu + i * n_grp;
        const double *lgp_i = ln_gamma_pure + i * n_grp;
        for (int g = 0; g < n_grp; ++g) {
            ln_gamma_r += nu_i[g] * (ln_Gamma_mix[g] - lgp_i[g]);
        }
        double ln_g = ln_gamma_c + ln_gamma_r;
        if (ln_g < -1.39) ln_g = -1.39;
        else if (ln_g > 2.31) ln_g = 2.31;
        double gam = exp(ln_g);
        if (gam < 0.25) gam = 0.25;
        else if (gam > 10.0) gam = 10.0;
        gamma_out[i] = gam;
    }
}

static void compute_two_compartment_flux(
    int n_comp,
    double t_sec,
    const double *surf_arr,
    const double *mat_arr,
    const double *mws,
    const double *inv_mws,
    const double *p_vap_pa,
    const double *crystal_rigidity,
    const double *fugacity_solid_clipped,
    int has_crystal,
    double inv_total_mass_0,
    double inv_film_ref,
    const double *k_m_boundary,
    const double *k_m_eff_0,
    const double *inv_theta_film,
    const double *inv_theta_mat,
    double inv_rt,
    int is_glass,
    int is_porous,
    double n_matrix_mmol,
    const double *m_mono,
    double beta_freundlich,
    int has_pore_coeff,
    const double *pore_coeff,
    double tau_diff_inv,
    double min_bloom,
    double tau_bloom_sec,
    const double *fixative_weight,
    double alpha_fix,
    int has_unifac,
    int n_grp,
    const double *r_i,
    const double *q_i,
    const double *l_i,
    const double *nu,
    const double *psi,
    const double *ln_gamma_pure,
    const double *Q_K,
    double unifac_z,
    double *flux_surf,
    double *flux_mat
) {
    for (int i = 0; i < n_comp; ++i) {
        flux_surf[i] = 0.0;
        flux_mat[i] = 0.0;
    }

    double surf_sum = 0.0;
    for (int i = 0; i < n_comp; ++i) surf_sum += surf_arr[i];

    double moles[MAX_COMP], x[MAX_COMP], gam[MAX_COMP];

    if (surf_sum > 1e-8) {
        double liq_s = 0.0;
        for (int i = 0; i < n_comp; ++i) {
            moles[i] = surf_arr[i] * inv_mws[i];
            liq_s += moles[i];
        }
        if (liq_s < 1e-12) liq_s = 1e-12;
        double inv_liq_s = 1.0 / liq_s;
        for (int i = 0; i < n_comp; ++i) x[i] = moles[i] * inv_liq_s;

        if (has_unifac) {
            compute_unifac_gammas(n_comp, n_grp, x, r_i, q_i, l_i, nu, psi, ln_gamma_pure, Q_K, unifac_z, gam);
        } else {
            for (int i = 0; i < n_comp; ++i) gam[i] = 1.0;
        }

        double bulk_mass_factor_base = 0.0;
        double area_mod = 1.0;
        if (is_glass) {
            double r = pow(surf_sum * inv_total_mass_0, 0.67);
            if (r < 0.04) r = 0.04;
            else if (r > 1.0) r = 1.0;
            area_mod = r;
        } else {
            double film_frac = surf_sum * inv_film_ref;
            if (film_frac < 1.0) {
                area_mod = pow(film_frac > 0.0 ? film_frac : 0.0, 0.67);
            }
        }

        double total_fix_s = 0.0;
        if (n_comp > 1 && alpha_fix > 0.0) {
            for (int i = 0; i < n_comp; ++i) total_fix_s += surf_arr[i] * fixative_weight[i];
        }
        double inv_surf_sum = 1.0 / surf_sum;

        for (int i = 0; i < n_comp; ++i) {
            double a_s = x[i] * gam[i];
            if (a_s > 1.0) a_s = 1.0;
            double p_pa = p_vap_pa[i];
            if (has_crystal && crystal_rigidity[i] > 0.0) {
                double bmf = (surf_arr[i] * inv_total_mass_0 - 0.15) / 0.35;
                if (bmf < 0.0) bmf = 0.0; else if (bmf > 1.0) bmf = 1.0;
                double sx = (x[i] - 0.45) / 0.55;
                if (sx < 0.0) sx = 0.0; else if (sx > 1.0) sx = 1.0;
                double solid_ex = sx * bmf * crystal_rigidity[i];
                p_pa *= ((1.0 - solid_ex) + solid_ex * fugacity_solid_clipped[i]);
            }
            double visc_mod_s = 1.0;
            if (n_comp > 1 && alpha_fix > 0.0) {
                double w_fix_other = (total_fix_s - surf_arr[i] * fixative_weight[i]) * inv_surf_sum;
                if (w_fix_other < 0.0) w_fix_other = 0.0;
                visc_mod_s = 1.0 / (1.0 + alpha_fix * w_fix_other);
            }
            double c_s = (a_s * p_pa * inv_theta_film[i] * inv_rt) * mws[i];
            flux_surf[i] = k_m_boundary[i] * c_s * area_mod * visc_mod_s;
        }
        (void)bulk_mass_factor_base;
    }

    if (is_porous) {
        double mat_sum = 0.0;
        for (int i = 0; i < n_comp; ++i) mat_sum += mat_arr[i];
        if (mat_sum > 1e-8) {
            double liq_m = 0.0;
            for (int i = 0; i < n_comp; ++i) {
                moles[i] = mat_arr[i] * inv_mws[i];
                liq_m += moles[i];
            }
            if (liq_m < 1e-12) liq_m = 1e-12;
            double tot_m_mol = liq_m + n_matrix_mmol;
            if (tot_m_mol < 1e-9) tot_m_mol = 1e-9;
            double inv_liq_m = 1.0 / liq_m;
            for (int i = 0; i < n_comp; ++i) x[i] = moles[i] * inv_liq_m;

            if (has_unifac) {
                compute_unifac_gammas(n_comp, n_grp, x, r_i, q_i, l_i, nu, psi, ln_gamma_pure, Q_K, unifac_z, gam);
            } else {
                for (int i = 0; i < n_comp; ++i) gam[i] = 1.0;
            }

            double sq_pore = (has_pore_coeff && t_sec > 0.0) ? sqrt(t_sec * tau_diff_inv) : 0.0;
            double pore_xi = sq_pore / (1.0 + sq_pore);
            double liq_frac = liq_m / tot_m_mol;
            double total_fix_m = 0.0;
            if (n_comp > 1 && alpha_fix > 0.0) {
                for (int i = 0; i < n_comp; ++i) total_fix_m += mat_arr[i] * fixative_weight[i];
            }
            double inv_mat_sum = 1.0 / mat_sum;

            for (int i = 0; i < n_comp; ++i) {
                double a_m = x[i] * gam[i];
                if (a_m > 1.0) a_m = 1.0;
                double a_m_eff = a_m * liq_frac;

                double p_pa = p_vap_pa[i];
                if (has_crystal && crystal_rigidity[i] > 0.0) {
                    double bmf = (mat_arr[i] * inv_total_mass_0 - 0.15) / 0.35;
                    if (bmf < 0.0) bmf = 0.0; else if (bmf > 1.0) bmf = 1.0;
                    double sx = (x[i] - 0.45) / 0.55;
                    if (sx < 0.0) sx = 0.0; else if (sx > 1.0) sx = 1.0;
                    double solid_ex = sx * bmf * crystal_rigidity[i];
                    p_pa *= ((1.0 - solid_ex) + solid_ex * fugacity_solid_clipped[i]);
                }

                double f_sorb = 1.0;
                if (beta_freundlich > 0.0) {
                    f_sorb = (mat_arr[i] > 1e-9)
                        ? pow(mat_arr[i] / (mat_arr[i] + m_mono[i] + 1e-9), beta_freundlich)
                        : 0.0;
                }

                double k_m_t = (has_pore_coeff && t_sec > 0.0)
                    ? (k_m_eff_0[i] / (1.0 + pore_coeff[i] * pore_xi))
                    : k_m_eff_0[i];

                double visc_mod_m = 1.0;
                if (n_comp > 1 && alpha_fix > 0.0) {
                    double w_fix_other = (total_fix_m - mat_arr[i] * fixative_weight[i]) * inv_mat_sum;
                    if (w_fix_other < 0.0) w_fix_other = 0.0;
                    visc_mod_m = 1.0 / (1.0 + alpha_fix * w_fix_other);
                }

                double c_m = (a_m_eff * f_sorb * p_pa * inv_theta_mat[i] * inv_rt) * mws[i];
                flux_mat[i] = k_m_t * c_m * visc_mod_m;
            }
        }
    }

    if (min_bloom < 0.999) {
        double bloom_mod = min_bloom + (1.0 - min_bloom) * (1.0 - exp(-t_sec / tau_bloom_sec));
        for (int i = 0; i < n_comp; ++i) {
            flux_surf[i] *= bloom_mod;
            flux_mat[i] *= bloom_mod;
        }
    }
}

static void step_mass_balance(
    int n_comp,
    int is_porous,
    double area_dt_1e3,
    const double *k_clear_dt,
    const double *k_wick_dt,
    const double *f_surf,
    const double *f_mat,
    double *m_surf,
    double *m_mat
) {
    for (int i = 0; i < n_comp; ++i) {
        double dm_evap_s = f_surf[i] * area_dt_1e3;
        double dm_evap_m = f_mat[i] * area_dt_1e3;
        double dm_wick = is_porous ? (m_surf[i] * k_wick_dt[i]) : 0.0;
        double dm_deg_s = m_surf[i] * k_clear_dt[i];
        double dm_deg_m = m_mat[i] * k_clear_dt[i];

        double tot_s_out = dm_evap_s + dm_wick + dm_deg_s;
        double scale_s = 1.0;
        if (tot_s_out > m_surf[i]) {
            double denom_s = tot_s_out > 1e-12 ? tot_s_out : 1e-12;
            scale_s = m_surf[i] / denom_s;
        }
        double dm_wick_actual = dm_wick * scale_s;
        double new_s = m_surf[i] - tot_s_out * scale_s;
        m_surf[i] = new_s > 0.0 ? new_s : 0.0;

        double m_mat_mid = m_mat[i] + dm_wick_actual;
        double tot_m_out = dm_evap_m + dm_deg_m;
        double scale_m = 1.0;
        if (tot_m_out > m_mat_mid) {
            double denom_m = tot_m_out > 1e-12 ? tot_m_out : 1e-12;
            scale_m = m_mat_mid / denom_m;
        }
        double new_m = m_mat_mid - tot_m_out * scale_m;
        m_mat[i] = new_m > 0.0 ? new_m : 0.0;
    }
}

int run_ode_loop(
    int n_comp,
    int total_steps,
    double dt_seconds,
    const double *masses_init,
    const double *mws,
    const double *inv_mws,
    const double *p_vap_pa,
    const double *crystal_rigidity,
    const double *fugacity_solid_clipped,
    int has_crystal,
    double inv_total_mass_0,
    double inv_film_ref,
    const double *k_m_boundary,
    const double *k_m_eff_0,
    const double *inv_theta_film,
    const double *inv_theta_mat,
    double inv_rt,
    int is_glass,
    int is_porous,
    double n_matrix_mmol,
    const double *m_mono,
    double beta_freundlich,
    int has_pore_coeff,
    const double *pore_coeff,
    double tau_diff_inv,
    double min_bloom,
    double tau_bloom_sec,
    double area_dt_1e3,
    const double *k_clear_dt,
    const double *k_wick_dt,
    const double *fixative_weight,
    double alpha_fix,
    int has_unifac,
    int n_grp,
    const double *r_i,
    const double *q_i,
    const double *l_i,
    const double *nu,
    const double *psi,
    const double *ln_gamma_pure,
    const double *Q_K,
    double unifac_z,
    double *m_surf_hist,
    double *m_mat_hist,
    double *f_surf_hist,
    double *f_mat_hist
) {
    if (n_comp > MAX_COMP || n_grp > MAX_GRP) return -1;

    double m_surf[MAX_COMP], m_mat[MAX_COMP], f_surf[MAX_COMP], f_mat[MAX_COMP];
    for (int i = 0; i < n_comp; ++i) {
        m_surf[i] = masses_init[i];
        m_mat[i] = 0.0;
    }

    compute_two_compartment_flux(
        n_comp, 0.0, m_surf, m_mat, mws, inv_mws, p_vap_pa, crystal_rigidity,
        fugacity_solid_clipped, has_crystal, inv_total_mass_0, inv_film_ref,
        k_m_boundary, k_m_eff_0, inv_theta_film, inv_theta_mat, inv_rt,
        is_glass, is_porous, n_matrix_mmol, m_mono, beta_freundlich,
        has_pore_coeff, pore_coeff, tau_diff_inv, min_bloom, tau_bloom_sec,
        fixative_weight, alpha_fix,
        has_unifac, n_grp, r_i, q_i, l_i, nu, psi, ln_gamma_pure, Q_K, unifac_z,
        f_surf, f_mat
    );

    for (int i = 0; i < n_comp; ++i) {
        m_surf_hist[i] = m_surf[i];
        m_mat_hist[i] = m_mat[i];
        f_surf_hist[i] = f_surf[i];
        f_mat_hist[i] = f_mat[i];
    }

    double curr_time_sec = 0.0;
    for (int step = 1; step <= total_steps; ++step) {
        curr_time_sec += dt_seconds;
        double total_mass = 0.0;
        for (int i = 0; i < n_comp; ++i) total_mass += m_surf[i] + m_mat[i];

        if (total_mass > 1e-6) {
            compute_two_compartment_flux(
                n_comp, curr_time_sec, m_surf, m_mat, mws, inv_mws, p_vap_pa, crystal_rigidity,
                fugacity_solid_clipped, has_crystal, inv_total_mass_0, inv_film_ref,
                k_m_boundary, k_m_eff_0, inv_theta_film, inv_theta_mat, inv_rt,
                is_glass, is_porous, n_matrix_mmol, m_mono, beta_freundlich,
                has_pore_coeff, pore_coeff, tau_diff_inv, min_bloom, tau_bloom_sec,
                fixative_weight, alpha_fix,
                has_unifac, n_grp, r_i, q_i, l_i, nu, psi, ln_gamma_pure, Q_K, unifac_z,
                f_surf, f_mat
            );

            step_mass_balance(
                n_comp, is_porous, area_dt_1e3, k_clear_dt, k_wick_dt,
                f_surf, f_mat, m_surf, m_mat
            );
        } else {
            for (int i = 0; i < n_comp; ++i) {
                f_surf[i] = 0.0;
                f_mat[i] = 0.0;
                m_surf[i] = 0.0;
                m_mat[i] = 0.0;
            }
        }

        int off = step * n_comp;
        for (int i = 0; i < n_comp; ++i) {
            m_surf_hist[off + i] = m_surf[i];
            m_mat_hist[off + i] = m_mat[i];
            f_surf_hist[off + i] = f_surf[i];
            f_mat_hist[off + i] = f_mat[i];
        }
    }
    return 0;
}

int run_ode_segment(
    int n_comp,
    int start_step,
    int end_step,
    double dt_seconds,
    double *m_surf_state,
    double *m_mat_state,
    const double *mws,
    const double *inv_mws,
    const double *p_vap_pa,
    const double *crystal_rigidity,
    const double *fugacity_solid_clipped,
    int has_crystal,
    double inv_total_mass_0,
    double inv_film_ref,
    const double *k_m_boundary,
    const double *k_m_eff_0,
    const double *inv_theta_film,
    const double *inv_theta_mat,
    double inv_rt,
    int is_glass,
    int is_porous,
    double n_matrix_mmol,
    const double *m_mono,
    double beta_freundlich,
    int has_pore_coeff,
    const double *pore_coeff,
    double tau_diff_inv,
    double min_bloom,
    double tau_bloom_sec,
    double area_dt_1e3,
    const double *k_clear_dt,
    const double *k_wick_dt,
    const double *fixative_weight,
    double alpha_fix,
    int has_unifac,
    int n_grp,
    const double *r_i,
    const double *q_i,
    const double *l_i,
    const double *nu,
    const double *psi,
    const double *ln_gamma_pure,
    const double *Q_K,
    double unifac_z,
    double *m_surf_hist,
    double *m_mat_hist,
    double *f_surf_hist,
    double *f_mat_hist
) {
    if (n_comp > MAX_COMP || n_grp > MAX_GRP || start_step < 1) return -1;
    if (end_step < start_step) return 0;

    double f_surf[MAX_COMP], f_mat[MAX_COMP];
    for (int step = start_step; step <= end_step; ++step) {
        double curr_time_sec = (double)step * dt_seconds;
        double total_mass = 0.0;
        for (int i = 0; i < n_comp; ++i) total_mass += m_surf_state[i] + m_mat_state[i];

        if (total_mass > 1e-6) {
            compute_two_compartment_flux(
                n_comp, curr_time_sec, m_surf_state, m_mat_state, mws, inv_mws, p_vap_pa, crystal_rigidity,
                fugacity_solid_clipped, has_crystal, inv_total_mass_0, inv_film_ref,
                k_m_boundary, k_m_eff_0, inv_theta_film, inv_theta_mat, inv_rt,
                is_glass, is_porous, n_matrix_mmol, m_mono, beta_freundlich,
                has_pore_coeff, pore_coeff, tau_diff_inv, min_bloom, tau_bloom_sec,
                fixative_weight, alpha_fix,
                has_unifac, n_grp, r_i, q_i, l_i, nu, psi, ln_gamma_pure, Q_K, unifac_z,
                f_surf, f_mat
            );

            step_mass_balance(
                n_comp, is_porous, area_dt_1e3, k_clear_dt, k_wick_dt,
                f_surf, f_mat, m_surf_state, m_mat_state
            );
        } else {
            for (int i = 0; i < n_comp; ++i) {
                f_surf[i] = 0.0;
                f_mat[i] = 0.0;
                m_surf_state[i] = 0.0;
                m_mat_state[i] = 0.0;
            }
        }

        int off = step * n_comp;
        for (int i = 0; i < n_comp; ++i) {
            m_surf_hist[off + i] = m_surf_state[i];
            m_mat_hist[off + i] = m_mat_state[i];
            f_surf_hist[off + i] = f_surf[i];
            f_mat_hist[off + i] = f_mat[i];
        }
    }
    return 0;
}
