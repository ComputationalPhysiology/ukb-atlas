FROM ghcr.io/fenics/dolfinx/dolfinx:stable

COPY . /repo
WORKDIR /repo

# The image has its own build of gmsh, which pip accepts; there is no gmsh wheel for
# Linux on arm64. pyvista is needed for clipping.
RUN python3 -m pip install --no-cache-dir ".[gmsh,pyvista]"

ENTRYPOINT ["ukb-atlas"]
