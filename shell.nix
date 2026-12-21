{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  packages = [
    (pkgs.python3.withPackages (ps: with ps; [
      numpy pandas scikit-learn matplotlib torch jinja2 joblib notebook ipykernel
    ]))
  ];
}
