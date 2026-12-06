import numpy as np


class Exporter:
    """Writes lattice data as legacy binary VTK on a regular grid (STRUCTURED_POINTS).

    A regular grid is fully described by its dimensions, origin and spacing, so
    unlike an UNSTRUCTURED_GRID no point coordinates or cell connectivity have to be
    stored -- the files only contain the actual data. Each lattice node is one VTK
    cell, the same as before, so the files look identical in ParaView.
    """

    def __init__(self, n):
        self.n = tuple(n)
        if len(self.n) not in (2, 3):
            raise Exception("Invalid dimensions")
        self.num_cells = 1
        for ni in self.n:
            self.num_cells *= ni
        print(f"Num cells: {self.num_cells}")

    def write_vtk(self, filename: str, data: dict = None):
        with open(filename, "wb") as file_id:
            self.__write_header(file_id)
            self.__write_grid(file_id)
            if data:
                self.__write_data(file_id, data)

    @staticmethod
    def __write_header(file_id):
        file_id.write(b"# vtk DataFile Version 3.0\n")
        file_id.write(b"lbm solver data\n")
        file_id.write(b"BINARY\n")
        file_id.write(b"DATASET STRUCTURED_POINTS\n")

    def __write_grid(self, file_id):
        # Data is stored per cell, so there is one more point than cells per direction.
        # In 2D the grid is a single layer of points in z.
        dims = [ni + 1 for ni in self.n] + ([1] if len(self.n) == 2 else [])
        file_id.write(f"DIMENSIONS {dims[0]} {dims[1]} {dims[2]}\n".encode("ascii"))
        file_id.write(b"ORIGIN 0 0 0\n")
        file_id.write(b"SPACING 1 1 1\n")

    @staticmethod
    def __write_array(file_id, array):
        # legacy VTK binary data is big-endian
        np.ascontiguousarray(array, dtype=">f4").tofile(file_id, sep="")
        file_id.write(b"\n")

    def __write_data(self, file_id, data: dict):
        d = len(self.n)
        file_id.write(f"CELL_DATA {self.num_cells}\n".encode("ascii"))

        # VTK expects x to vary fastest, but the lattice arrays are indexed [x, y(, z)]
        # in C order (last index fastest), so reverse the spatial axes before writing.
        file_id.write(b"SCALARS density float 1\nLOOKUP_TABLE default\n")
        self.__write_array(file_id, np.asarray(data["density"]).transpose())

        file_id.write(b"VECTORS velocity float\n")
        velocity = np.asarray(data["velocity"])
        if d == 2:  # VTK vectors always have 3 components
            velocity = np.pad(velocity, ((0, 0), (0, 0), (0, 1)), mode="constant")
        spatial_reversed = tuple(range(d - 1, -1, -1)) + (d,)
        self.__write_array(file_id, velocity.transpose(spatial_reversed))
