import os
import numpy as np
import torch
from utils.graphics_utils import BasicPointCloud
from utils.ply_utils import PLY_TYPES, VERTEX_ELEMENT, read_ply, write_ply
from instantgs import ActiveShDegree, gaussian_model


class GaussianModel:
    sh_rest_exponent = "f_rest_exponent"

    def __init__(self, sh_degree=3):
        self.active_sh_degree_ref = ActiveShDegree(0)
        self.max_sh_degree = sh_degree

    @property
    def get_xyz(self):
        return self.gaussian_parameters.xyz

    @property
    def get_scaling(self):
        return torch.exp(self.gaussian_parameters.scaling)

    @property
    def get_rotation(self):
        return torch.nn.functional.normalize(self.gaussian_parameters.rotation)

    @property
    def get_opacity(self):
        return torch.sigmoid(self.gaussian_parameters.opacity)

    @property
    def get_features_dc(self):
        return self.gaussian_parameters.dc

    @property
    def get_features_rest(self):
        return gaussian_model.features(self.gaussian_parameters, include_dc=False)

    @property
    def get_features(self):
        return gaussian_model.features(self.gaussian_parameters, include_dc=True)

    def get_covariance(self, scaling_modifier=1):
        return gaussian_model.covariance(self.gaussian_parameters, scaling_modifier)

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float, pcd_init_opacity):
        self.spatial_lr_scale = spatial_lr_scale
        points = torch.from_numpy(np.ascontiguousarray(pcd.points, dtype=np.float32))
        colors = torch.from_numpy(np.ascontiguousarray(pcd.colors, dtype=np.float32))
        print("Number of points at initialisation : ", points.shape[0])
        self.gaussian_parameters = gaussian_model.point_cloud_parameters(
            points=points, colors=colors, opacity=float(pcd_init_opacity))

    def setup_training(self, training_args, schedule):
        steps = np.arange(training_args.iterations, dtype=np.float64)

        def lr_steps(lr_init, lr_final):
            return get_expon_lr_func(lr_init, lr_final, training_args.iterations)(steps).tolist()

        events = schedule.density_iterations.values()
        structure = any(event.structure_densify for event in events)
        densification = structure or any(event.long_axis_split for event in events)
        self.training_storage = gaussian_model.create_training_storage(
            self.gaussian_parameters, training_args, structure=structure, densification=densification,
            initial_capacity=training_args.initial_capacity,
            xyz_lr=lr_steps(training_args.position_lr_init * self.spatial_lr_scale,
                            training_args.position_lr_final * self.spatial_lr_scale),
            scaling_lr=lr_steps(training_args.scaling_lr_init, training_args.scaling_lr_final),
            rotation_lr=lr_steps(training_args.rotation_lr_init, training_args.rotation_lr_final))
        self.training_storage.add_initial_gaussians(min(self.active_sh_degree, training_args.sh_degree),
                                                    sample_bbox_faces=not training_args.no_sample_bbox_faces)
        self.max_sh_degree = training_args.sh_degree

    def release_training_storage(self):
        del self.training_storage

    def construct_list_of_attributes(self):
        xyz = ["x", "y", "z"]
        dc = [f"f_dc_{i}" for i in range(3)]
        rest = [f"f_rest_{i}" for i in range(3 * ((self.max_sh_degree + 1) ** 2 - 1))]
        scales = [f"scale_{i}" for i in range(3)]
        rotations = [f"rot_{i}" for i in range(4)]
        return xyz, dc, rest, ["opacity"], scales, rotations

    def save_ply(self, path):
        # SH-rest PLY properties store int8 codes, each property with one power-of-two exponent per 32 vertices.
        groups = self.construct_list_of_attributes()
        rest = groups[2]
        vertex_dtype = np.dtype([(name, PLY_TYPES["char" if group is rest else "float"])
                                 for group in groups for name in group])
        vertex_bytes, exponent_bytes = (data.numpy() for data in gaussian_model.pack_model_ply(
            self.gaussian_parameters, vertex_width=vertex_dtype.itemsize, sh_rest_values=len(rest)))
        elements = [(VERTEX_ELEMENT, vertex_bytes.reshape(-1).view(vertex_dtype))]
        if rest:
            exponent_dtype = np.dtype([(name, PLY_TYPES["char"]) for name in rest])
            elements.append((self.sh_rest_exponent, exponent_bytes.reshape(-1).view(exponent_dtype)))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_ply(path, elements)

    def load_ply(self, path):
        plydata = read_ply(path)
        vertex = plydata[VERTEX_ELEMENT]
        rest_count = sum(name.startswith("f_rest_") for name in vertex.dtype.names)
        degree_counts = [3 * ((degree + 1) ** 2 - 1) for degree in range(4)]
        if rest_count not in degree_counts:
            raise ValueError(f"{path}: f_rest property count must be 0, 9, 24 or 45, got {rest_count}")
        self.max_sh_degree = degree_counts.index(rest_count)
        groups = self.construct_list_of_attributes()
        rest = groups[2]
        properties = [ply_columns(vertex, names, path, ("<f4", "|i1") if names is rest else ("<f4",))
                      for names in groups]
        exponents, offsets = None, []
        if rest and vertex.dtype[rest[0]] == np.int8:
            exponents = plydata[self.sh_rest_exponent]
            offsets = ply_columns(exponents, rest, path, ("|i1",))
        self.gaussian_parameters = gaussian_model.load_model_ply(
            vertex, properties, exponents=exponents, offsets=offsets, path=os.fspath(path),
            exponent_name=self.sh_rest_exponent)
        self.active_sh_degree_ref = ActiveShDegree(self.max_sh_degree)

    @property
    def active_sh_degree(self):
        return self.active_sh_degree_ref.value


def ply_columns(records, names, path, allowed):
    columns = []
    for name in names:
        if name not in records.dtype.fields:
            raise ValueError(f"{path}: no field of name {name}")
        dtype, offset = records.dtype.fields[name]
        if dtype.str not in allowed:
            expected = " or ".join(np.dtype(code).name for code in allowed)
            raise ValueError(f"{path}: {name} must be {expected}, got {dtype}")
        allowed = (dtype.str,)
        columns.append(offset)
    return columns


def get_expon_lr_func(lr_init, lr_final, max_steps):
    if lr_init == lr_final:
        return lambda step: np.full(np.shape(step), lr_init)
    log_init, log_final = np.log(lr_init), np.log(lr_final)

    def lr_at(step):
        t = step / max_steps
        return np.exp(log_init * (1 - t) + log_final * t)

    return lr_at
