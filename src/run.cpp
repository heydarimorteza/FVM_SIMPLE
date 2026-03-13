// CFD Solver with Viscous Dissipation — Refactored Part 1: Core Solver
#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <vector>
#include <string>
#include <stdexcept>

namespace Const {
    constexpr double PI         = 3.14159265358979323846;
    constexpr double RHO_FLUID  = 1164.0;
    constexpr double CP_FLUID   = 1006.0;
    constexpr double MIU_FLUID  = 1.885e-5;
    constexpr double COND_FLUID = 0.026;
    constexpr double T_INLET    = 295.0;
    constexpr double T_WALL_HOT = 340.0;
    constexpr double RHO_REF    = 1115.9;
    constexpr double KINF       = 0.688;
    constexpr double C_FAPP     = 3.2e-5;
    constexpr int    MAX_ITER   = 20000;
}

using Array1D = std::vector<double>;
using Array2D = std::vector<std::vector<double>>;

static Array2D make2D(int rows, int cols, double val = 0.0) {
    return Array2D(rows, Array1D(cols, val));
}

static std::ofstream openFile(const std::string& name) {
    std::ofstream f(name);
    if (!f.is_open()) throw std::runtime_error("Cannot open: " + name);
    return f;
}

static void writeProfile(const std::string& filename,
                         const Array1D& x, const Array1D& y,
                         int start, int end) {
    auto f = openFile(filename);
    for (int i = start; i <= end; ++i)
        f << x[i] << "   " << y[i] << "\n";
}

struct Grid {
    int imax, jmax;
    double l, R1, R2, Dz, Dr;
    Array1D z, zf, r, rf, zu, zv, ru, rv;
    Grid(int im, int jm, double l_, double R1_, double R2_)
        : imax(im), jmax(jm), l(l_), R1(R1_), R2(R2_), Dz(0), Dr(0),
          z(im+1,0), zf(im+1,0), r(jm+1,0), rf(jm+1,0),
          zu(im+1,0), zv(im+1,0), ru(jm+1,0), rv(jm+1,0) {}
};

struct Properties {
    Array2D Rho, Cp, Cond, Miu;
    Properties(int im, int jm)
        : Rho(make2D(im+1,jm+1)), Cp(make2D(im+1,jm+1)),
          Cond(make2D(im+1,jm+1)), Miu(make2D(im+1,jm+1)) {}
};

struct FlowField {
    Array2D u, v, pe, press, du, dv, T;
    Array2D u_Old, v_Old, press_Old, T_Old;
    FlowField(int im, int jm)
        : u(make2D(im+1,jm+1)), v(make2D(im+1,jm+1)),
          pe(make2D(im+1,jm+1)), press(make2D(im+1,jm+1)),
          du(make2D(im+1,jm+1)), dv(make2D(im+1,jm+1)),
          T(make2D(im+1,jm+1)), u_Old(make2D(im+1,jm+1)),
          v_Old(make2D(im+1,jm+1)), press_Old(make2D(im+1,jm+1)),
          T_Old(make2D(im+1,jm+1)) {}
};

struct Areas {
    Array2D n_u,s_u,e_u,w_u,p_u;
    Array2D n_v,s_v,e_v,w_v,p_v;
    Array2D n,s,e,w;
    Areas(int im, int jm)
        : n_u(make2D(im+1,jm+1)), s_u(make2D(im+1,jm+1)),
          e_u(make2D(im+1,jm+1)), w_u(make2D(im+1,jm+1)),
          p_u(make2D(im+1,jm+1)), n_v(make2D(im+1,jm+1)),
          s_v(make2D(im+1,jm+1)), e_v(make2D(im+1,jm+1)),
          w_v(make2D(im+1,jm+1)), p_v(make2D(im+1,jm+1)),
          n(make2D(im+1,jm+1)), s(make2D(im+1,jm+1)),
          e(make2D(im+1,jm+1)), w(make2D(im+1,jm+1)) {}
};

struct SolverState {
    Array1D aap,aan,aas,aaw,aae,fi,Ssc;
    Array1D apt,aet,awt,ant,ast,sct,st,TT;
    double endx=0,endy=0,endp=0,endt=0;
    double residualx=0,residualy=0,residualp=0,residualtt=0;
    double Alpha_u=0.8, Alpha_v=0.8, Alpha_p=0.4;
    double Re=100.0, Umax=0.0;
    Array1D tm,hi,ho,Nui,Nuo,u_aver,p_aver,Umean;
    int iteration=0, it=0, cont=0;
    std::ofstream Data_Errorz,Data_Errorr,Data_Errorp,Data_Errort;
    explicit SolverState(int sz)
        : aap(sz,0),aan(sz,0),aas(sz,0),aaw(sz,0),aae(sz,0),
          fi(sz,0),Ssc(sz,0),apt(sz,0),aet(sz,0),awt(sz,0),
          ant(sz,0),ast(sz,0),sct(sz,0),st(sz,0),TT(sz,0),
          tm(sz,0),hi(sz,0),ho(sz,0),Nui(sz,0),Nuo(sz,0),
          u_aver(sz,0),p_aver(sz,0),Umean(sz,0) {}
};

// forward declarations
void properties(Grid&,Properties&,SolverState&);
void grid_generation(Grid&,Areas&);
void initial_condition(FlowField&);
void boundary_conditions(Grid&,FlowField&,SolverState&);
void boundary_conditions2(Grid&,FlowField&);
void solver(Grid&,Areas&,Properties&,FlowField&,SolverState&);
void solve_z_momentum(Grid&,Areas&,Properties&,FlowField&,SolverState&);
void coeff_z(Grid&,Areas&,Properties&,FlowField&,SolverState&,int);
void tdma1(Grid&,SolverState&);
void solve_r_momentum(Grid&,Areas&,Properties&,FlowField&,SolverState&);
void coeff_r(Grid&,Areas&,Properties&,FlowField&,SolverState&,int);
void tdma2(Grid&,SolverState&);
void solve_p(Grid&,Areas&,Properties&,FlowField&,SolverState&);
void coeff_p1(Grid&,Areas&,Properties&,FlowField&,SolverState&,int);
void coeff_p2(Grid&,Areas&,Properties&,FlowField&,SolverState&,int);
void tdma3(Grid&,SolverState&);
void tdma4(Grid&,SolverState&);
void correction(Grid&,FlowField&,SolverState&);
void solver_e(Grid&,Areas&,Properties&,FlowField&,SolverState&);
void coeff_e(Grid&,Areas&,Properties&,FlowField&,SolverState&,int);
void tdma5(Grid&,SolverState&);
// post-processing (Part 2)
void Result(Grid&,FlowField&);
void velocity_output(Grid&,FlowField&);
void u_average(Grid&,FlowField&,SolverState&);
void fanning(Grid&,FlowField&,Properties&,SolverState&);
void Temperature_output(Grid&,FlowField&);
void output(Grid&,FlowField&,Properties&,SolverState&);
void u_profile(Grid&,FlowField&);
void T_profile(Grid&,FlowField&);
void heat_av(Grid&,SolverState&);
void calc(Grid&,FlowField&,SolverState&);
void tau(Grid&,FlowField&,Properties&,SolverState&);
void tau_r(Grid&,FlowField&,Properties&);

int main()
{
    constexpr int    IMAX=1800, JMAX=48;
    constexpr double L=10.0, R1=25e-3, R2=50e-3;

    Grid        grid(IMAX,JMAX,L,R1,R2);
    Properties  props(IMAX,JMAX);
    FlowField   flow(IMAX,JMAX);
    Areas       areas(IMAX,JMAX);
    SolverState state(std::max(IMAX,JMAX)+10);

    state.Data_Errorz.open("Data_Errorz.dat");
    state.Data_Errorr.open("Data_Errorr.dat");
    state.Data_Errorp.open("Data_Errorp.dat");
    state.Data_Errort.open("Data_Errort.dat");
    if (!state.Data_Errorz||!state.Data_Errorr||
        !state.Data_Errorp||!state.Data_Errort)
        throw std::runtime_error("Cannot open error-log files.");

    properties(grid,props,state);
    grid_generation(grid,areas);
    initial_condition(flow);
    boundary_conditions(grid,flow,state);

    for (int iter=0; iter<Const::MAX_ITER; ++iter) {
        ++state.iteration;
        solver(grid,areas,props,flow,state);
        boundary_conditions(grid,flow,state);
        double e2=std::min(std::min(state.endx,state.endy),state.endp);
        if (e2>=100.0) break;
        if (iter==Const::MAX_ITER-1)
            std::cerr<<"Warning: momentum loop did not converge.\n";
    }

    Result(grid,flow);
    velocity_output(grid,flow);
    u_average(grid,flow,state);
    fanning(grid,flow,props,state);

    state.cont=0;
    boundary_conditions2(grid,flow);

    for (int iter=0; iter<Const::MAX_ITER; ++iter) {
        ++state.it;
        solver_e(grid,areas,props,flow,state);
        boundary_conditions2(grid,flow);
        if (state.endt>=50.0) break;
        if (iter==Const::MAX_ITER-1)
            std::cerr<<"Warning: energy loop did not converge.\n";
    }

    Temperature_output(grid,flow);
    output(grid,flow,props,state);
    u_profile(grid,flow);
    calc(grid,flow,state);
    T_profile(grid,flow);
    heat_av(grid,state);
    tau(grid,flow,props,state);
    tau_r(grid,flow,props);

    std::cout<<"The solution is converged\n";
    std::cin.get();
    return 0;
}

void properties(Grid& g, Properties& p, SolverState& s) {
    for (int i=1;i<=g.imax;++i)
        for (int j=1;j<=g.jmax;++j) {
            p.Rho[i][j]=Const::RHO_FLUID; p.Cp[i][j]=Const::CP_FLUID;
            p.Miu[i][j]=Const::MIU_FLUID; p.Cond[i][j]=Const::COND_FLUID;
        }
    int im=g.imax/2, jm=g.jmax/2;
    s.Umax=(p.Miu[im][jm]*s.Re)/(p.Rho[im][jm]*2.0*(g.R2-g.R1));
}

void grid_generation(Grid& g, Areas& a) {
    g.z[1]=0; g.z[g.imax]=g.l;
    g.zf[1]=0; g.zf[2]=0; g.zf[g.imax]=g.l;
    g.Dz=g.l/(g.imax-2);
    g.z[2]=g.Dz/2.0;
    for (int i=3;i<=g.imax-1;++i) g.z[i]=g.z[i-1]+g.Dz;
    for (int i=3;i<=g.imax-1;++i) g.zf[i]=(g.z[i]+g.z[i+1])/2.0;

    g.r[1]=g.R1; g.r[g.jmax]=g.R2;
    g.rf[1]=g.R1; g.rf[2]=g.R1; g.rf[g.jmax]=g.R2;
    g.Dr=(g.R2-g.R1)/(g.jmax-2);
    g.r[2]=g.R1+g.Dr/2.0;
    for (int j=3;j<=g.jmax-1;++j) g.r[j]=g.r[j-1]+g.Dr;
    for (int j=3;j<=g.jmax-1;++j) g.rf[j]=(g.r[j]+g.r[j+1])/2.0;

    for (int i=1;i<=g.imax;++i){g.zu[i]=g.zf[i];g.zv[i]=g.z[i];}
    for (int j=1;j<=g.jmax;++j){g.ru[j]=g.r[j]; g.rv[j]=g.rf[j];}

    for (int i=2;i<=g.imax-1;++i)
        for (int j=2;j<=g.jmax-1;++j) {
            a.n_u[i][j]=std::abs(2*Const::PI*g.rf[j+1]*(g.z[i-1]-g.z[i]));
            a.s_u[i][j]=std::abs(2*Const::PI*g.rf[j]  *(g.z[i-1]-g.z[i]));
            a.e_u[i][j]=std::abs(2*Const::PI*g.r[j]*(g.rf[j+1]-g.rf[j]));
            a.w_u[i][j]=std::abs(2*Const::PI*g.r[j]*(g.rf[j+1]-g.rf[j]));
            a.p_u[i][j]=std::abs(2*Const::PI*g.r[j]*(g.z[i-1]-g.z[i]));
            a.n_v[i][j]=std::abs(2*Const::PI*g.r[j]  *(g.zf[i+1]-g.zf[i]));
            a.s_v[i][j]=std::abs(2*Const::PI*g.r[j-1]*(g.zf[i+1]-g.zf[i]));
            a.e_v[i][j]=std::abs(2*Const::PI*g.rf[j]*(g.r[j]-g.r[j-1]));
            a.w_v[i][j]=std::abs(2*Const::PI*g.rf[j]*(g.r[j]-g.r[j-1]));
            a.p_v[i][j]=std::abs(2*Const::PI*g.rf[j]*(g.r[j]-g.r[j-1]));
            a.n[i][j]=std::abs(2*Const::PI*g.rf[j+1]*(g.zf[i+1]-g.zf[i]));
            a.s[i][j]=std::abs(2*Const::PI*g.rf[j]  *(g.zf[i+1]-g.zf[i]));
            a.e[i][j]=std::abs(2*Const::PI*g.r[j]*(g.rf[j+1]-g.rf[j]));
            a.w[i][j]=std::abs(2*Const::PI*g.r[j]*(g.rf[j+1]-g.rf[j]));
        }
}

void initial_condition(FlowField& f) {
    auto z2=[](Array2D& a){for(auto& r:a)std::fill(r.begin(),r.end(),0.0);};
    z2(f.u);z2(f.v);z2(f.pe);z2(f.press);z2(f.T);
    z2(f.u_Old);z2(f.v_Old);z2(f.press_Old);z2(f.T_Old);
}

void boundary_conditions(Grid& g, FlowField& f, SolverState& s) {
    for (int j=2;j<=g.jmax-1;++j){
        f.u[1][j]=s.Umax;f.u[2][j]=s.Umax;
        f.v[1][j]=0;f.pe[1][j]=0;f.press[1][j]=0;
    }
    for (int i=1;i<=g.imax;++i){
        f.u[i][1]=0;f.v[i][1]=0;f.v[i][2]=0;f.pe[i][1]=0;
    }
    for (int j=2;j<=g.jmax-1;++j){
        f.u[g.imax][j]=f.u[g.imax-1][j];
        f.v[g.imax][j]=f.v[g.imax-1][j];
        f.pe[g.imax][j]=0;
    }
    for (int i=1;i<=g.imax;++i){
        f.u[i][g.jmax]=0;f.v[i][g.jmax]=0;f.pe[i][g.jmax]=0;
    }
}

void boundary_conditions2(Grid& g, FlowField& f) {
    for (int j=2;j<=g.jmax-1;++j) f.T[1][j]=Const::T_INLET;
    for (int i=1;i<=g.imax;++i){
        f.T[i][g.jmax]=Const::T_WALL_HOT;
        f.T[i][1]=Const::T_INLET;
    }
    for (int j=2;j<=g.jmax-1;++j) f.T[g.imax][j]=f.T[g.imax-1][j];
}

void solver(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s) {
    solve_z_momentum(g,a,p,f,s);
    solve_r_momentum(g,a,p,f,s);
    for (int k=0;k<3;++k) solve_p(g,a,p,f,s);
    correction(g,f,s);
    std::cout<<"\n";
}

void solve_z_momentum(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s) {
    double res=0,residual=0;
    for (int jjn=2;jjn<=g.jmax-1;++jjn){
        residual+=res; res=0;
        coeff_z(g,a,p,f,s,jjn);
        tdma1(g,s);
        for (int in=3;in<=g.imax-1;++in){
            f.u[in][jjn]=s.fi[in-2];
            res+=s.Ssc[in-2]+s.aap[in-2]*f.u[in][jjn]
                +s.aae[in-2]*f.u[in+1][jjn]+s.aaw[in-2]*f.u[in-1][jjn];
        }
    }
    residual=std::abs(residual)/((g.imax-2)*(g.jmax-2));
    std::cout<<s.iteration<<"---"<<std::abs(residual-s.residualx)<<"---";
    if (std::abs(residual-s.residualx)<1e-12) ++s.endx;
    s.Data_Errorz<<residual<<"\n";
    s.residualx=residual;
}

void coeff_z(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s,int jjn) {
    for (int in=3;in<=g.imax-1;++in){
        double Fw=0.5*a.w_u[in][jjn]*((p.Rho[in][jjn]+p.Rho[in-1][jjn])*0.5*f.u[in][jjn]
                                      +(p.Rho[in-1][jjn]+p.Rho[in-2][jjn])*0.5*f.u[in-1][jjn]);
        double Fe=0.5*a.e_u[in][jjn]*((p.Rho[in][jjn]+p.Rho[in+1][jjn])*0.5*f.u[in+1][jjn]
                                      +(p.Rho[in-1][jjn]+p.Rho[in][jjn])*0.5*f.u[in][jjn]);
        double Fs=0.5*a.s_u[in][jjn]*((p.Rho[in][jjn]+p.Rho[in][jjn-1])*0.5*f.v[in][jjn]
                                      +(p.Rho[in-1][jjn]+p.Rho[in-1][jjn-1])*0.5*f.v[in-1][jjn]);
        double Fn=0.5*a.n_u[in][jjn]*((p.Rho[in][jjn]+p.Rho[in][jjn+1])*0.5*f.v[in][jjn+1]
                                      +(p.Rho[in-1][jjn]+p.Rho[in-1][jjn+1])*0.5*f.v[in-1][jjn+1]);
        double Dw=p.Miu[in-1][jjn]*a.w_u[in][jjn]/(g.zu[in]-g.zu[in-1]);
        double De=p.Miu[in][jjn]*a.e_u[in][jjn]/(g.zu[in+1]-g.zu[in]);
        double Ds=a.s_u[in][jjn]*(p.Miu[in-1][jjn]+p.Miu[in][jjn]+p.Miu[in-1][jjn-1]+p.Miu[in][jjn-1])
                 /(4.0*std::abs(g.r[jjn]-g.r[jjn-1]));
        double Dn=a.n_u[in][jjn]*(p.Miu[in-1][jjn+1]+p.Miu[in][jjn+1]+p.Miu[in-1][jjn]+p.Miu[in][jjn])
                 /(4.0*std::abs(g.r[jjn+1]-g.r[jjn]));
        double PEw=Fw/Dw,PEe=Fe/De,PEs=Fs/Ds,PEn=Fn/Dn;
        double aw=Dw*std::max(0.0,1.0-0.5*PEw)+std::max(Fw,0.0);
        double ae=De*std::max(0.0,1.0-0.5*PEe)+std::max(-Fe,0.0);
        double an=Dn*std::max(0.0,1.0-0.5*PEn)+std::max(-Fn,0.0);
        double as=Ds*std::max(0.0,1.0-0.5*PEs)+std::max(Fs,0.0);
        double F=(Fe-Fw)+(Fn-Fs);
        double sc=as*f.u[in][jjn-1]+an*f.u[in][jjn+1];
        double ap=ae+aw+as+an;
        if (in==3)        {sc+=aw*f.u[in-1][jjn];aw=0;}
        if (in==g.imax-1) {sc+=ae*f.u[in+1][jjn];ae=0;}
        if (F>0) ap+=F; else sc+=-F*f.u[in][jjn];
        sc+=(f.press[in-1][jjn]-f.press[in][jjn])*a.p_u[in][jjn];
        ap/=s.Alpha_u;
        sc+=(1.0-s.Alpha_u)*ap*f.u[in][jjn];
        f.du[in][jjn]=a.p_u[in][jjn]/ap;
        s.aap[in-2]=ap;s.aae[in-2]=ae;s.aaw[in-2]=aw;s.Ssc[in-2]=sc;
    }
}

void tdma1(Grid& g,SolverState& s) {
    for (int ii=2;ii<=g.imax-3;++ii){
        double fac=-s.aaw[ii]/s.aap[ii-1];
        s.aap[ii]+=s.aae[ii-1]*fac;
        s.Ssc[ii]-=s.Ssc[ii-1]*fac;
    }
    s.fi[g.imax-3]=s.Ssc[g.imax-3]/s.aap[g.imax-3];
    for (int ii=1;ii<=g.imax-4;++ii){
        int jj=g.imax-3-ii;
        s.fi[jj]=(s.Ssc[jj]+s.aae[jj]*s.fi[jj+1])/s.aap[jj];
    }
}

void solve_r_momentum(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s) {
    double res=0,residual=0;
    for (int in=2;in<=g.imax-1;++in){
        residual+=res; res=0;
        coeff_r(g,a,p,f,s,in);
        tdma2(g,s);
        for (int jjn=3;jjn<=g.jmax-1;++jjn){
            f.v[in][jjn]=s.fi[jjn-2];
            res+=s.Ssc[jjn-2]+s.aap[jjn-2]*f.v[in][jjn]
                +s.aan[jjn-2]*f.v[in][jjn+1]+s.aas[jjn-2]*f.v[in][jjn-1];
        }
    }
    residual=std::abs(residual)/((g.imax-2)*(g.jmax-3));
    std::cout<<std::abs(residual-s.residualy)<<"---";
    if (std::abs(residual-s.residualy)<1e-12) ++s.endy;
    s.Data_Errorr<<residual<<"\n";
    s.residualy=residual;
}


// CFD Solver with Viscous Dissipation — Refactored Part 2: Post-Processing
// Include Part 1 header or compile together with Part 1

// ============================================================
// Continuing from Part 1 — coeff_r, tdma2, pressure, correction,
// energy solver, and all post-processing functions
// ============================================================

void coeff_r(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s,int in) {
    for (int jjn=3;jjn<=g.jmax-1;++jjn){
        double Fw=0.5*a.w_v[in][jjn]*((p.Rho[in][jjn]+p.Rho[in-1][jjn])*0.5*f.u[in][jjn]
                                      +(p.Rho[in-1][jjn-1]+p.Rho[in][jjn-1])*0.5*f.u[in][jjn-1]);
        double Fe=0.5*a.e_v[in][jjn]*((p.Rho[in+1][jjn]+p.Rho[in][jjn])*0.5*f.u[in+1][jjn]
                                      +(p.Rho[in][jjn-1]+p.Rho[in+1][jjn-1])*0.5*f.u[in+1][jjn-1]);
        double Fs=0.5*a.s_v[in][jjn]*((p.Rho[in][jjn-1]+p.Rho[in][jjn-2])*0.5*f.v[in][jjn-1]
                                      +(p.Rho[in][jjn]+p.Rho[in][jjn-1])*0.5*f.v[in][jjn]);
        double Fn=0.5*a.n_v[in][jjn]*((p.Rho[in][jjn]+p.Rho[in][jjn-1])*0.5*f.v[in][jjn]
                                      +(p.Rho[in][jjn+1]+p.Rho[in][jjn])*0.5*f.v[in][jjn+1]);
        double Dw=a.w_v[in][jjn]*(p.Miu[in-1][jjn-1]+p.Miu[in][jjn-1]+p.Miu[in-1][jjn]+p.Miu[in][jjn])
                 /(4.0*(g.z[in]-g.z[in-1]));
        double De=a.e_v[in][jjn]*(p.Miu[in][jjn-1]+p.Miu[in+1][jjn-1]+p.Miu[in][jjn]+p.Miu[in+1][jjn])
                 /(4.0*(g.z[in+1]-g.z[in]));
        double Ds=a.s_v[in][jjn]*p.Miu[in][jjn-1]/std::abs(g.rf[jjn]-g.rf[jjn-1]);
        double Dn=a.n_v[in][jjn]*p.Miu[in][jjn]  /std::abs(g.rf[jjn+1]-g.rf[jjn]);
        double PEw=Fw/Dw,PEe=Fe/De,PEs=Fs/Ds,PEn=Fn/Dn;
        double aw=Dw*std::max(0.0,1.0-0.5*PEw)+std::max(Fw,0.0);
        double ae=De*std::max(0.0,1.0-0.5*PEe)+std::max(-Fe,0.0);
        double an=Dn*std::max(0.0,1.0-0.5*PEn)+std::max(-Fn,0.0);
        double as=Ds*std::max(0.0,1.0-0.5*PEs)+std::max(Fs,0.0);
        double F=(Fe-Fw)+(Fn-Fs);
        double sc=aw*f.v[in-1][jjn]+ae*f.v[in+1][jjn];
        double ap=as+an+aw+ae;
        if (jjn==3)        {sc+=as*f.v[in][jjn-1];as=0;}
        if (jjn==g.jmax-1) {sc+=an*f.v[in][jjn+1];an=0;}
        if (F>0) ap+=F; else sc+=-F*f.v[in][jjn];
        sc+=(f.press[in][jjn-1]-f.press[in][jjn])*a.p_v[in][jjn];
        ap/=s.Alpha_v;
        sc+=(1.0-s.Alpha_v)*ap*f.v[in][jjn];
        f.dv[in][jjn]=a.p_v[in][jjn]/ap;
        s.aap[jjn-2]=ap;s.aas[jjn-2]=as;s.aan[jjn-2]=an;s.Ssc[jjn-2]=sc;
    }
}

void tdma2(Grid& g,SolverState& s) {
    for (int jj=2;jj<=g.jmax-3;++jj){
        double fac=-s.aas[jj]/s.aap[jj-1];
        s.aap[jj]+=s.aan[jj-1]*fac;
        s.Ssc[jj]-=s.Ssc[jj-1]*fac;
    }
    s.fi[g.jmax-3]=s.Ssc[g.jmax-3]/s.aap[g.jmax-3];
    for (int jj=1;jj<=g.jmax-4;++jj){
        int ii=g.jmax-3-jj;
        s.fi[ii]=(s.Ssc[ii]+s.aan[ii]*s.fi[ii+1])/s.aap[ii];
    }
}

// ============================================================
//  Pressure solver
// ============================================================
void solve_p(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s) {
    double res=0,residual=0;
    for (int in=2;in<=g.imax-1;++in){
        coeff_p2(g,a,p,f,s,in);
        tdma3(g,s);
        for (int jjn=2;jjn<=g.jmax-1;++jjn)
            f.pe[in][jjn]=s.fi[jjn-1];
    }
    for (int jjn=2;jjn<=g.jmax-1;++jjn){
        residual+=res; res=0;
        coeff_p1(g,a,p,f,s,jjn);
        tdma4(g,s);
        for (int in=2;in<=g.imax-1;++in){
            f.pe[in][jjn]=s.fi[in-1];
            res+=s.Ssc[in-1]+s.aap[in-1]*f.pe[in][jjn]
                +s.aae[in-1]*f.pe[in+1][jjn]+s.aaw[in-1]*f.pe[in-1][jjn];
        }
    }
    residual=std::abs(residual)/((g.imax-2)*(g.jmax-2));
    std::cout<<std::abs(residual-s.residualp)<<"---";
    if (std::abs(residual-s.residualp)<1e-6) ++s.endp;
    s.Data_Errorp<<residual<<"\n";
    s.residualp=residual;
}

void coeff_p2(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s,int in) {
    for (int jjn=2;jjn<=g.jmax-1;++jjn){
        double aw=a.w[in][jjn]*(p.Rho[in][jjn]+p.Rho[in-1][jjn])*0.5*f.du[in][jjn];
        double ae=a.e[in][jjn]*(p.Rho[in+1][jjn]+p.Rho[in][jjn])*0.5*f.du[in+1][jjn];
        double an=a.n[in][jjn]*(p.Rho[in][jjn+1]+p.Rho[in][jjn])*0.5*f.dv[in][jjn+1];
        double as=a.s[in][jjn]*(p.Rho[in][jjn]+p.Rho[in][jjn-1])*0.5*f.dv[in][jjn];
        double Fw=a.w[in][jjn]*(p.Rho[in][jjn]+p.Rho[in-1][jjn])*0.5*f.u[in][jjn];
        double Fe=a.e[in][jjn]*(p.Rho[in+1][jjn]+p.Rho[in][jjn])*0.5*f.u[in+1][jjn];
        double Fs=a.s[in][jjn]*(p.Rho[in][jjn]+p.Rho[in][jjn-1])*0.5*f.v[in][jjn];
        double Fn=a.n[in][jjn]*(p.Rho[in][jjn+1]+p.Rho[in][jjn])*0.5*f.v[in][jjn+1];
        double Bp=-((Fe-Fw)+(Fn-Fs));
        double sc=aw*f.pe[in-1][jjn]+ae*f.pe[in+1][jjn]+Bp;
        double ap=an+as+aw+ae;
        if (jjn==2)        {sc+=as*f.pe[in][jjn-1];as=0;}
        if (jjn==g.jmax-1) {sc+=an*f.pe[in][jjn+1];an=0;}
        s.aap[jjn-1]=ap;s.aas[jjn-1]=as;s.aan[jjn-1]=an;s.Ssc[jjn-1]=sc;
    }
}

void coeff_p1(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s,int jjn) {
    for (int in=2;in<=g.imax-1;++in){
        double aw=a.w[in][jjn]*(p.Rho[in][jjn]+p.Rho[in-1][jjn])*0.5*f.du[in][jjn];
        double ae=a.e[in][jjn]*(p.Rho[in+1][jjn]+p.Rho[in][jjn])*0.5*f.du[in+1][jjn];
        double an=a.n[in][jjn]*(p.Rho[in][jjn+1]+p.Rho[in][jjn])*0.5*f.dv[in][jjn+1];
        double as=a.s[in][jjn]*(p.Rho[in][jjn]+p.Rho[in][jjn-1])*0.5*f.dv[in][jjn];
        double Fw=a.w[in][jjn]*(p.Rho[in][jjn]+p.Rho[in-1][jjn])*0.5*f.u[in][jjn];
        double Fe=a.e[in][jjn]*(p.Rho[in+1][jjn]+p.Rho[in][jjn])*0.5*f.u[in+1][jjn];
        double Fs=a.s[in][jjn]*(p.Rho[in][jjn]+p.Rho[in][jjn-1])*0.5*f.v[in][jjn];
        double Fn=a.n[in][jjn]*(p.Rho[in][jjn+1]+p.Rho[in][jjn])*0.5*f.v[in][jjn+1];
        double Bp=-((Fe-Fw)+(Fn-Fs));
        double sc=as*f.pe[in][jjn-1]+an*f.pe[in][jjn+1]+Bp;
        double ap=ae+aw+as+an;
        if (in==2)        {sc+=aw*f.pe[in-1][jjn];aw=0;}
        if (in==g.imax-1) {sc+=ae*f.pe[in+1][jjn];ae=0;}
        s.aap[in-1]=ap;s.aae[in-1]=ae;s.aaw[in-1]=aw;s.Ssc[in-1]=sc;
    }
}

void tdma3(Grid& g,SolverState& s) {
    for (int ii=2;ii<=g.jmax-2;++ii){
        double fac=-s.aas[ii]/s.aap[ii-1];
        s.aap[ii]+=s.aan[ii-1]*fac;
        s.Ssc[ii]-=s.Ssc[ii-1]*fac;
    }
    s.fi[g.jmax-2]=s.Ssc[g.jmax-2]/s.aap[g.jmax-2];
    for (int jj=1;jj<=g.jmax-3;++jj){
        int ii=g.jmax-2-jj;
        s.fi[ii]=(s.Ssc[ii]+s.aan[ii]*s.fi[ii+1])/s.aap[ii];
    }
}

void tdma4(Grid& g,SolverState& s) {
    for (int ii=2;ii<=g.imax-2;++ii){
        double fac=-s.aaw[ii]/s.aap[ii-1];
        s.aap[ii]+=s.aae[ii-1]*fac;
        s.Ssc[ii]-=s.Ssc[ii-1]*fac;
    }
    s.fi[g.imax-2]=s.Ssc[g.imax-2]/s.aap[g.imax-2];
    for (int ii=1;ii<=g.imax-3;++ii){
        int jj=g.imax-2-ii;
        s.fi[jj]=(s.Ssc[jj]+s.aae[jj]*s.fi[jj+1])/s.aap[jj];
    }
}

void correction(Grid& g,FlowField& f,SolverState& s) {
    for (int i=3;i<=g.imax-1;++i)
        for (int j=2;j<=g.jmax-1;++j)
            f.u[i][j]+=f.du[i][j]*(f.pe[i-1][j]-f.pe[i][j]);
    for (int j=3;j<=g.jmax-1;++j)
        for (int i=2;i<=g.imax-1;++i)
            f.v[i][j]+=f.dv[i][j]*(f.pe[i][j-1]-f.pe[i][j]);
    for (int i=2;i<=g.imax-1;++i)
        for (int j=2;j<=g.jmax-1;++j){
            f.press[i][j]+=s.Alpha_p*f.pe[i][j];
            f.pe[i][j]=0;
        }
}

// ============================================================
//  Energy solver
// ============================================================
void solver_e(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s) {
    double rest=0,residualt=0;
    s.residualtt = 0; // reset each call so delta is meaningful
    for (int jjn=2;jjn<=g.jmax-1;++jjn){
        coeff_e(g,a,p,f,s,jjn);
        tdma5(g,s);
        for (int in=2;in<=g.imax-1;++in)
            f.T[in][jjn]=s.TT[in-1];
    }
    for (int jjn=g.jmax-1;jjn>1;--jjn){
        coeff_e(g,a,p,f,s,jjn);
        tdma5(g,s);
        for (int in=2;in<=g.imax-1;++in){
            f.T[in][jjn]=s.TT[in-1];
            rest+=s.sct[in-1]+s.apt[in-1]*f.T[in][jjn]
                 +s.aet[in-1]*f.T[in+1][jjn]+s.awt[in-1]*f.T[in-1][jjn];
        }
    }
    residualt=std::abs(rest)/((g.imax-2)*(g.jmax-3));
    std::cout<<std::abs(residualt-s.residualtt)<<"\n"<<std::abs(residualt)<<"\n";
    if (std::abs(residualt-s.residualtt)<1e-15) ++s.endt;
    s.Data_Errort<<residualt<<"\n";
    s.residualtt=residualt;
}

void coeff_e(Grid& g,Areas& a,Properties& p,FlowField& f,SolverState& s,int jjn) {
    for (int in=2;in<=g.imax-1;++in){
        double Dwt=p.Cond[in-1][jjn]*a.w[in][jjn]/(g.z[in]-g.z[in-1]);
        double Det=p.Cond[in+1][jjn]*a.e[in][jjn]/(g.z[in+1]-g.z[in]);
        double Dst=p.Cond[in][jjn-1]*a.s[in][jjn]/(g.r[jjn]-g.r[jjn-1]);
        double Dnt=p.Cond[in][jjn+1]*a.n[in][jjn]/(g.r[jjn+1]-g.r[jjn]);
        double Fet=p.Rho[in+1][jjn]*p.Cp[in+1][jjn]*f.u[in+1][jjn]*a.e[in][jjn];
        double Fwt=p.Rho[in-1][jjn]*p.Cp[in-1][jjn]*f.u[in][jjn]  *a.w[in][jjn];
        double Fst=p.Rho[in][jjn-1]*p.Cp[in][jjn-1]*f.v[in][jjn]  *a.s[in][jjn];
        double Fnt=p.Rho[in][jjn+1]*p.Cp[in][jjn+1]*f.v[in][jjn+1]*a.n[in][jjn];
        double PEwt=Fwt/Dwt,PEet=Fet/Det,PEst=Fst/Dst,PEnt=Fnt/Dnt;
        s.awt[in-1]=Dwt*std::max(0.0,1.0-0.5*PEwt)+std::max(Fwt,0.0);
        s.aet[in-1]=Det*std::max(0.0,1.0-0.5*PEet)+std::max(-Fet,0.0);
        s.ant[in-1]=Dnt*std::max(0.0,1.0-0.5*PEnt)+std::max(-Fnt,0.0);
        s.ast[in-1]=Dst*std::max(0.0,1.0-0.5*PEst)+std::max(Fst,0.0);
        double Fnet=Fet-Fwt+Fnt-Fst;
        if (in>2 && in<g.imax-1){
            s.sct[in-1]=s.ant[in-1]*f.T[in][jjn+1]+s.ast[in-1]*f.T[in][jjn-1];
            s.st [in-1]=-(s.ant[in-1]+s.ast[in-1]);
            s.apt[in-1]=s.awt[in-1]+s.aet[in-1]+Fnet-s.st[in-1];
        } else if (in==2){
            s.sct[in-1]=s.ant[in-1]*f.T[in][jjn+1]+s.ast[in-1]*f.T[in][jjn-1]
                       +s.awt[in-1]*f.T[in-1][jjn];
            s.st [in-1]=-(s.ant[in-1]+s.ast[in-1]+s.awt[in-1]);
            s.apt[in-1]=s.aet[in-1]+Fnet-s.st[in-1];
            s.awt[in-1]=0;
        } else {
            s.sct[in-1]=s.ant[in-1]*f.T[in][jjn+1]+s.ast[in-1]*f.T[in][jjn-1]
                       +s.aet[in-1]*f.T[in+1][jjn];
            s.st [in-1]=-(s.ant[in-1]+s.ast[in-1]+s.aet[in-1]);
            s.apt[in-1]=s.awt[in-1]+Fnet-s.st[in-1];
            s.aet[in-1]=0;
        }
    }
}

void tdma5(Grid& g,SolverState& s) {
    for (int ii=2;ii<=g.imax-2;++ii){
        double fac=-s.awt[ii]/s.apt[ii-1];
        s.apt[ii]+=s.aet[ii-1]*fac;
        s.sct[ii]-=s.sct[ii-1]*fac;
    }
    s.TT[g.imax-2]=s.sct[g.imax-2]/s.apt[g.imax-2];
    for (int ii=1;ii<=g.imax-3;++ii){
        int jj=g.imax-2-ii;
        s.TT[jj]=(s.sct[jj]+s.aet[jj]*s.TT[jj+1])/s.apt[jj];
    }
}

// ============================================================
//  Post-processing
// ============================================================
void Result(Grid& g,FlowField& f) {
    auto out=openFile("Mesh.dat");
    out<<"variables=x,y,u,v,pe,press,T\nzone i="<<g.imax<<" j="<<g.jmax<<"\n";
    for (int j=1;j<=g.jmax;++j)
        for (int i=1;i<=g.imax;++i)
            out<<g.z[i]<<"   "<<g.r[j]<<"   "<<f.u[i][j]<<"   "<<f.v[i][j]
               <<"   "<<f.pe[i][j]<<"   "<<f.press[i][j]<<"   "<<f.T[i][j]<<"\n";
}

void velocity_output(Grid& g,FlowField& f) {
    auto out=openFile("velocity.dat");
    out<<"variables=z,u\nzone i="<<g.imax<<"\n";
    for (int i=1;i<=g.imax;++i)
        out<<g.z[i]<<"   "<<f.u[i][g.jmax/2]<<"\n";
}

void u_average(Grid& g,FlowField& f,SolverState& s) {
    Array1D inf1(g.imax+1,0.0), infp(g.imax+1,0.0), fr(g.imax+1,0.0);
    double inf2=0;
    for (int j=2;j<=g.jmax-1;++j)
        inf2+=2*g.r[j]*(g.r[j+1]-g.r[j]);
    for (int i=3;i<=g.imax-1;++i){
        for (int j=2;j<=g.jmax-1;++j){
            inf1[i]+=f.u[i][j]*2*g.r[j]*(g.r[j+1]-g.r[j]);
            infp[i]+=f.press[i][j]*2*g.r[j]*(g.r[j+1]-g.r[j]);
        }
        s.u_aver[i]=inf1[i]/inf2;
        s.p_aver[i]=infp[i]/inf2;
        fr[i]=((g.R2-g.R1)*(s.p_aver[i-1]-s.p_aver[i]))
             /(Const::RHO_REF*s.u_aver[i]*s.u_aver[i]*(g.z[i]-g.z[i-1]));
    }
    auto out=openFile("u_average.dat");
    out<<"variables=z,uave,pave,f.Re\nzone i="<<g.imax-3<<"\n";
    for (int i=3;i<=g.imax-1;++i)
        out<<g.z[i]<<"   "<<s.u_aver[i]<<"   "<<s.p_aver[i]
           <<"   "<<fr[i]*s.Re<<"\n";
}

void fanning(Grid& g,FlowField& f,Properties& p,SolverState& s) {
    double Rs=g.R1/g.R2;
    double RR=(1-Rs*Rs)/(2*std::log(1.0/Rs));
    double Rm=g.R2*std::sqrt(RR);
    double Rms=Rm/g.R2;
    Array1D filocal(g.imax+1,0),folocal(g.imax+1,0),flocal(g.imax+1,0);
    Array1D filocal2(g.imax+1,0),folocal2(g.imax+1,0),flocal2(g.imax+1,0);
    int im=g.imax/2, jm=g.jmax/2;
    double miu_ref=p.Miu[im][jm];
    for (int i=3;i<=g.imax-1;++i){
        double dp=s.p_aver[i-1]-s.p_aver[i];
        double dz=g.z[i]-g.z[i-1];
        double dh=2*(g.R2-g.R1);
        filocal[i]=((f.press[2][2]-f.press[i][2])/(g.z[i]-g.z[2]))*dh*(Rm*Rm-g.R1*g.R1)
                  /(s.Re*miu_ref*s.u_aver[i]*g.R1);
        folocal[i]=((f.press[2][g.jmax-1]-f.press[i][g.jmax-1])/(g.z[i]-g.z[2]))*dh*(g.R2*g.R2-Rm*Rm)
                  /(s.Re*miu_ref*s.u_aver[i]*g.R2);
        filocal2[i]=(dp/dz)*dh*(Rm*Rm-g.R1*g.R1)/(s.Re*miu_ref*s.u_aver[i]*g.R1);
        folocal2[i]=(dp/dz)*dh*(g.R2*g.R2-Rm*Rm)/(s.Re*miu_ref*s.u_aver[i]*g.R2);
        flocal[i] =(filocal[i] *g.R1+folocal[i] *g.R2)/(g.R1+g.R2);
        flocal2[i]=(filocal2[i]*g.R1+folocal2[i]*g.R2)/(g.R1+g.R2);
        s.Umean[i]=(dp/dz)*g.R2*g.R2*(1+Rs*Rs-2*Rms*Rms)/(8*miu_ref);
    }
    auto out=openFile("fanning.dat");
    out<<"variables=z,f.Re,f2.Re,Umean,Uerror\nzone i="<<g.imax-3<<"\n";
    for (int i=3;i<=g.imax-1;++i)
        out<<g.z[i]<<"   "<<flocal[i]*s.Re<<"   "<<flocal2[i]*s.Re
           <<"   "<<s.Umean[i]<<"   "<<s.u_aver[i]-s.Umean[i]<<"\n";
}

void Temperature_output(Grid& g,FlowField& f) {
    auto out=openFile("Temperature.dat");
    out<<"variables=x,y,u,v,T,press\nzone i="<<g.imax-1<<" j="<<g.jmax<<"\n";
    for (int j=1;j<=g.jmax;++j)
        for (int i=2;i<=g.imax-1;++i)   // stop at imax-1 so i+1 is always valid
            out<<g.z[i]<<"   "<<g.r[j]<<"   "
               <<(f.u[i][j]+f.u[i+1][j])*0.5<<"   "
               <<(f.v[i][j]+f.v[i][j+1])*0.5<<"   "
               <<f.T[i][j]<<"   "<<f.press[i][j]<<"\n";
}

void output(Grid& g,FlowField& f,Properties& p,SolverState& s) {
    Array1D Tslope_i(g.imax+1,0),Tslope_o(g.imax+1,0);
    Array1D hi1(g.imax+1,0),Nui1(g.imax+1,0);
    Array1D ho1(g.imax+1,0),Nuo1(g.imax+1,0);
    Array1D qi(g.imax+1,0),qo(g.imax+1,0);
    Array1D zp(g.imax+1,0);
    int jm=g.jmax;
    double dh=2.0*(g.R2-g.R1);

    for (int i=1;i<=g.imax;++i){
        double int1=0,int2=0;
        zp[i]=g.z[i]/g.l;
        for (int j=2;j<=g.jmax-1;++j){
            int1+=g.r[j]*f.u[i][j]*f.T[i][j]*(g.r[j+1]-g.r[j-1]);
            int2+=g.r[j]*f.u[i][j]*(g.r[j+1]-g.r[j-1]);
        }
        s.tm[i]=(int2!=0)?int1/int2:0;

        // Inner wall (j=1) — quadratic extrapolation for dT/dr
        Tslope_i[i]=std::abs(
            f.T[i][1]*(2*g.r[1]-g.r[2]-g.r[3])/((g.r[1]-g.r[2])*(g.r[1]-g.r[3]))
           +f.T[i][2]*(2*g.r[1]-g.r[1]-g.r[3])/((g.r[2]-g.r[1])*(g.r[2]-g.r[3]))
           +f.T[i][3]*(2*g.r[1]-g.r[1]-g.r[2])/((g.r[3]-g.r[1])*(g.r[3]-g.r[2])));
        double dTi=std::abs(f.T[i][1]-s.tm[i]);
        hi1[i]=(dTi>0)?p.Cond[i][1]*Tslope_i[i]/dTi:0;
        Nui1[i]=hi1[i]*dh/p.Cond[i][1];

        // Outer wall (j=jmax) — quadratic extrapolation for dT/dr
        Tslope_o[i]=std::abs(
            f.T[i][jm-2]*(2*g.r[jm]-g.r[jm-1]-g.r[jm])/((g.r[jm-2]-g.r[jm-1])*(g.r[jm-2]-g.r[jm]))
           +f.T[i][jm-1]*(2*g.r[jm]-g.r[jm-1]-g.r[jm])/((g.r[jm-1]-g.r[jm-2])*(g.r[jm-1]-g.r[jm]))
           +f.T[i][jm]  *(2*g.r[jm]-g.r[jm-2]-g.r[jm-1])/((g.r[jm]-g.r[jm-2])*(g.r[jm]-g.r[jm-1])));
        double dTo=std::abs(f.T[i][jm]-s.tm[i]);
        ho1[i]=(dTo>0)?p.Cond[i][jm]*Tslope_o[i]/dTo:0;
        Nuo1[i]=ho1[i]*dh/p.Cond[i][jm];

        // Simple first-order wall gradients
        s.hi[i]=std::abs(p.Cond[i][jm]*(f.T[i][2]-f.T[i][1])
                /((g.r[2]-g.r[1])*std::max(std::abs(f.T[i][1]-s.tm[i]),1e-30)));
        s.Nui[i]=s.hi[i]*dh/p.Cond[i][jm];
        qi[i]=std::abs(p.Cond[i][2]*(f.T[i][2]-f.T[i][1])/(g.r[2]-g.r[1]));

        s.ho[i]=std::abs(p.Cond[i][jm]*(f.T[i][jm]-f.T[i][jm-1])
                /((g.r[jm]-g.r[jm-1])*std::max(std::abs(f.T[i][jm]-s.tm[i]),1e-30)));
        s.Nuo[i]=s.ho[i]*dh/p.Cond[i][jm];
        qo[i]=std::abs(p.Cond[i][jm-1]*(f.T[i][jm]-f.T[i][jm-1])/(g.r[jm]-g.r[jm-1]));

        std::cout<<g.z[i]<<"   "<<Nui1[i]<<"\n";
    }

    {
        auto out=openFile("output.dat");
        out<<"variables=z,Nui,hi,Nuo,ho,tm,Nui1,hi1,Nuo1,ho1\nzone i="<<g.imax<<"\n";
        for (int i=1;i<=g.imax;++i)
            out<<g.z[i]<<"   "<<s.Nui[i]<<"   "<<s.hi[i]<<"   "
               <<s.Nuo[i]<<"   "<<s.ho[i]<<"   "<<s.tm[i]<<"   "
               <<Nui1[i]<<"   "<<hi1[i]<<"   "<<Nuo1[i]<<"   "<<ho1[i]<<"\n";
    }

    writeProfile("Nusi.dat",  zp, s.Nui, 1, g.imax);
    writeProfile("hci.dat",   zp, s.hi,  1, g.imax);
    writeProfile("Nuso.dat",  zp, s.Nuo, 1, g.imax);
    writeProfile("hco.dat",   zp, s.ho,  1, g.imax);
    writeProfile("Tbulk.dat", zp, s.tm,  1, g.imax);

    // dti = |T_wall_hot - tm|,  dto = |tm - T_inlet|
    Array1D dti(g.imax+1,0), dto(g.imax+1,0);
    for (int i=1;i<=g.imax;++i){
        dti[i]=std::abs(Const::T_WALL_HOT-s.tm[i]);
        dto[i]=std::abs(s.tm[i]-Const::T_INLET);
    }
    writeProfile("dti.dat",    zp, dti, 1, g.imax);
    writeProfile("dto.dat",    zp, dto, 1, g.imax);
    writeProfile("flux_i.dat", zp, qi,  1, g.imax);
    writeProfile("flux_o.dat", zp, qo,  1, g.imax);
}

void u_profile(Grid& g,FlowField& f) {
    Array1D rd(g.jmax+1,0);
    for (int j=1;j<=g.jmax;++j)
        rd[j]=(g.r[j]-g.R1)/(g.R2-g.R1);

    {
        auto out=openFile("u_profile.dat");
        out<<"variables=r,u_inlet,u_middle,u_outlet\nzone j="<<g.jmax<<"\n";
        for (int j=1;j<=g.jmax;++j)
            out<<g.r[j]<<"   "<<f.u[4][j]<<"   "<<f.u[270][j]<<"   "<<f.u[699][j]<<"\n";
    }
    writeProfile("u_pr1.dat", rd, Array1D(f.u[4].begin(),  f.u[4].end()),   1, g.jmax);
    writeProfile("u_pr2.dat", rd, Array1D(f.u[20].begin(), f.u[20].end()),  1, g.jmax);
    writeProfile("u_pr3.dat", rd, Array1D(f.u[500].begin(),f.u[500].end()), 1, g.jmax);
}

void T_profile(Grid& g,FlowField& f) {
    Array1D rd(g.jmax+1,0);
    for (int j=1;j<=g.jmax;++j)
        rd[j]=(g.r[j]-g.R1)/(g.R2-g.R1);

    {
        auto out=openFile("T_profile.dat");
        out<<"variables=r,T4,T40,T200,T400,T560,T699\nzone j="<<g.jmax<<"\n";
        for (int j=1;j<=g.jmax;++j)
            out<<g.r[j]<<"   "<<f.T[4][j]<<"   "<<f.T[40][j]<<"   "
               <<f.T[200][j]<<"   "<<f.T[400][j]<<"   "<<f.T[560][j]
               <<"   "<<f.T[699][j]<<"\n";
    }
    writeProfile("T_pr1.dat", rd, Array1D(f.T[4].begin(),   f.T[4].end()),   1, g.jmax);
    writeProfile("T_pr2.dat", rd, Array1D(f.T[20].begin(),  f.T[20].end()),  1, g.jmax);
    writeProfile("T_pr3.dat", rd, Array1D(f.T[200].begin(), f.T[200].end()), 1, g.jmax);
    writeProfile("T_pr4.dat", rd, Array1D(f.T[590].begin(), f.T[590].end()), 1, g.jmax);
    writeProfile("T_pr5.dat", rd, Array1D(f.T[1394].begin(),f.T[1394].end()),1, g.jmax);
}

void heat_av(Grid& g,SolverState& s) {
    double hi_av=0,ho_av=0,Nui_av=0,Nuo_av=0,Le=0;
    for (int i=2;i<=g.imax-1;++i){
        double dz=g.z[i+1]-g.z[i];
        hi_av  +=s.hi[i] *dz;
        ho_av  +=s.ho[i] *dz;
        Nui_av +=s.Nui[i]*dz;
        Nuo_av +=s.Nuo[i]*dz;
        Le+=dz;
    }
    if (Le>0){ hi_av/=Le; ho_av/=Le; Nui_av/=Le; Nuo_av/=Le; }
    auto out=openFile("heat_av.dat");
    out<<"hi_av="<<hi_av<<"   Nui_av="<<Nui_av
       <<"   ho_av="<<ho_av<<"   Nuo_av="<<Nuo_av<<"\n";
}

void calc(Grid& g,FlowField& f,SolverState& s) {
    Array1D fri(g.imax+1,0);
    for (int i=3;i<=g.imax-1;++i)
        fri[i]=((g.R2-g.R1)*(f.press[i][g.jmax/2]-f.press[i-1][g.jmax/2]))
              /(Const::RHO_REF*s.Umax*s.Umax*(g.z[i]-g.z[i-1]));
    auto out=openFile("calc.dat");
    out<<"variables=z,f.Re\nzone i="<<g.imax-3<<"\n";
    for (int i=3;i<=g.imax-1;++i)
        out<<g.z[i]<<"   "<<fri[i]*s.Re<<"\n";
}

void tau(Grid& g,FlowField& f,Properties& p,SolverState& s) {
    Array1D tau_i(g.imax+1,0),tau_o(g.imax+1,0);
    Array1D fri(g.imax+1,0),fro(g.imax+1,0),frt(g.imax+1,0);
    Array1D fapp(g.imax+1,0),z_plus(g.imax+1,0),zp(g.imax+1,0);
    int jm=g.jmax;
    for (int i=1;i<=g.imax;++i){
        tau_o[i]=p.Miu[i][jm]*(f.u[i][jm-1]-f.u[i][jm])/(g.r[jm]-g.r[jm-1]);
        tau_i[i]=p.Miu[i][1] *(f.u[i][2]   -f.u[i][1]) /(g.r[2]  -g.r[1]);
        double dyn=0.5*p.Rho[i][1]*s.Umax*s.Umax;
        fri[i]=(dyn>0)?tau_i[i]/dyn:0;
        fro[i]=(dyn>0)?tau_o[i]/(0.5*p.Rho[i][jm]*s.Umax*s.Umax):0;
        frt[i]=(fri[i]*g.R1+fro[i]*g.R2)/(g.R1+g.R2);
        z_plus[i]=g.z[i]/(s.Re*2*(g.R2-g.R1));
        double zp_i=z_plus[i];
        fapp[i]=(1.0/s.Re)*(3.44*std::pow(zp_i,-0.5)
                +(Const::KINF/(4*zp_i)+frt[i]*s.Re-3.44*std::pow(zp_i,-0.5))
                /(1+Const::C_FAPP*std::pow(zp_i,-2)));
        zp[i]=g.z[i]/g.l;
    }
    {
        auto out=openFile("tau.dat");
        for (int i=1;i<=g.imax;++i)
            out<<zp[i]<<"   "<<s.Re*frt[i]<<"   "<<tau_i[i]<<"   "
               <<tau_o[i]<<"   "<<frt[i]<<"   "<<fri[i]<<"   "
               <<fro[i]<<"   "<<fapp[i]*s.Re<<"\n";
    }
    writeProfile("taui.dat", zp, tau_i, 1, g.imax);
    writeProfile("tauo.dat", zp, tau_o, 1, g.imax);
    writeProfile("pois.dat", zp, [&](){
        Array1D tmp(g.imax+1,0);
        for(int i=1;i<=g.imax;++i) tmp[i]=s.Re*frt[i];
        return tmp;}(), 1, g.imax);
}

void tau_r(Grid& g,FlowField& f,Properties& p) {
    Array1D tau_arr(g.jmax+1,0);
    int im=g.imax-2;
    for (int j=2;j<=g.jmax;++j)
        tau_arr[j]=std::abs(p.Miu[im][j]*(f.u[im][j-1]-f.u[im][j])
                            /(g.r[j]-g.r[j-1]));
    auto out=openFile("tau_r.dat");
    for (int j=2;j<=g.jmax;++j)
        out<<tau_arr[j]<<"   "<<f.u[im][j]<<"\n";
}

