Name:           agymolden
Version:        1.2.2
Release:        1%{?dist}
Summary:        Molden-inspired 3D Z-Matrix molecular builder & quantum chemistry suite

License:        MIT
URL:            https://github.com/eiktdmo/agymolden
Source0:        %{name}-%{version}.tar.gz
BuildArch:      noarch

Requires:       python3 >= 3.10
Requires:       python3-pyqt6
Requires:       python3-pyopengl
Requires:       python3-numpy
Requires:       python3-scipy
Requires:       python3-matplotlib
Recommends:     python3-scikit-image
Suggests:       xtb

%description
AgyMolden is a modern PyQt6 / OpenGL 3.3+ molecular modeling suite and quantum
chemistry workbench featuring billboard impostor-sphere & SSAO rendering for
10,000+ atom structures, SEQCROW-style steric/catalysis descriptors (%V_bur,
Sterimol L/B1/B5, Tolman Cone Angle), native multi-engine log parsing (ORCA,
Gaussian, Q-Chem, NWChem, Quantum ESPRESSO, VASP, ADF/AMS), NMR spectrum
plotting, live 3D symmetry element overlays, and QC Doctor diagnostics.

%prep
%setup -q

%build
# Pure Python application; no native compilation required.

%install
rm -rf %{buildroot}
install -d %{buildroot}%{_libdir}/agymolden/assets
install -d %{buildroot}%{_bindir}
install -d %{buildroot}%{_datadir}/applications
install -d %{buildroot}%{_datadir}/metainfo
install -d %{buildroot}%{_datadir}/icons/hicolor/256x256/apps

cp -a agymolden %{buildroot}%{_libdir}/agymolden/
install -m 0644 run.py requirements.txt pyproject.toml README.md %{buildroot}%{_libdir}/agymolden/
install -m 0644 assets/icon-256.png %{buildroot}%{_libdir}/agymolden/assets/icon-256.png

cat > %{buildroot}%{_bindir}/agymolden <<'EOF'
#!/usr/bin/env bash
export PYTHONPATH="%{_libdir}/agymolden${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m agymolden "$@"
EOF
chmod 0755 %{buildroot}%{_bindir}/agymolden

install -m 0644 assets/icon-256.png %{buildroot}%{_datadir}/icons/hicolor/256x256/apps/org.agymolden.AgyMolden.png
install -m 0644 assets/icon-256.png %{buildroot}%{_datadir}/icons/hicolor/256x256/apps/agymolden.png
install -m 0644 packaging/desktop/org.agymolden.AgyMolden.desktop %{buildroot}%{_datadir}/applications/org.agymolden.AgyMolden.desktop
install -m 0644 packaging/desktop/org.agymolden.AgyMolden.metainfo.xml %{buildroot}%{_datadir}/metainfo/org.agymolden.AgyMolden.metainfo.xml

%files
%license README.md
%{_bindir}/agymolden
%{_libdir}/agymolden/
%{_datadir}/applications/org.agymolden.AgyMolden.desktop
%{_datadir}/metainfo/org.agymolden.AgyMolden.metainfo.xml
%{_datadir}/icons/hicolor/256x256/apps/org.agymolden.AgyMolden.png
%{_datadir}/icons/hicolor/256x256/apps/agymolden.png

%changelog
* Sat Dec 12 2026 Prof. Andres Reyes <maintainers@agyapps.org> - 1.2.2-1
- Phase 2 release: GL 3.3+ impostors/SSAO, SEQCROW sterics, multi-engine parsers, 3D symmetry overlay
