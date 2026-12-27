// Small, allocation-light Gaussian transform helpers shared by renderer and tests.

/** Compute Sigma = R diag(scale^2) R^T from quaternion w,x,y,z into xx,xy,xz,yy,yz,zz. */
export function gaussianCovariance(sx, sy, sz, w, x, y, z, out, offset = 0) {
  const n = Math.hypot(w, x, y, z);
  if (!(n > 1e-12) || !Number.isFinite(n)) { w = 1; x = 0; y = 0; z = 0; }
  else { w /= n; x /= n; y /= n; z /= n; }
  const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - w * z), r02 = 2 * (x * z + w * y);
  const r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - w * x);
  const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
  const s0 = sx * sx, s1 = sy * sy, s2 = sz * sz;
  out[offset] = r00 * r00 * s0 + r01 * r01 * s1 + r02 * r02 * s2;
  out[offset + 1] = r00 * r10 * s0 + r01 * r11 * s1 + r02 * r12 * s2;
  out[offset + 2] = r00 * r20 * s0 + r01 * r21 * s1 + r02 * r22 * s2;
  out[offset + 3] = r10 * r10 * s0 + r11 * r11 * s1 + r12 * r12 * s2;
  out[offset + 4] = r10 * r20 * s0 + r11 * r21 * s1 + r12 * r22 * s2;
  out[offset + 5] = r20 * r20 * s0 + r21 * r21 * s1 + r22 * r22 * s2;
}

/** Camera basis: local +X right, +Y up, forward from eye to target. */
export function makeCameraBasis(eye, target, worldUp, width, height, fovDegrees = 45) {
  let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  let n = Math.hypot(fx, fy, fz);
  if (!(n > 1e-12) || !Number.isFinite(n)) {
    fx = 0; fy = 0; fz = -1;
  } else {
    fx /= n; fy /= n; fz /= n;
  }
  let rx = fy * worldUp[2] - fz * worldUp[1];
  let ry = fz * worldUp[0] - fx * worldUp[2];
  let rz = fx * worldUp[1] - fy * worldUp[0];
  n = Math.hypot(rx, ry, rz);
  if (!(n > 1e-10) || !Number.isFinite(n)) { rx = 1; ry = 0; rz = 0; n = 1; }
  rx /= n; ry /= n; rz /= n;
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;
  const safeFov = Number.isFinite(fovDegrees) ? Math.min(Math.max(fovDegrees, 1e-3), 179.999) : 45;
  const focal = (height * 0.5) / Math.tan((safeFov * Math.PI) / 360);
  return {
    eyeX: eye[0], eyeY: eye[1], eyeZ: eye[2],
    rx, ry, rz, ux, uy, uz, fx, fy, fz,
    width, height, focal,
  };
}

/**
 * Project a Gaussian center and its 3D covariance into a pixel-space conic.
 * Covariance is xx,xy,xz,yy,yz,zz at `offset`. Fills out.sx, out.sy, out.depth,
 * out.a, out.b, out.c and out.radius (3 sigma, pixels). Returns false when the
 * splat is behind the camera, singular or non-finite.
 */
export function projectGaussian(px, py, pz, cov, offset, camera, out, lowPass = 0.3) {
  const dx = px - camera.eyeX, dy = py - camera.eyeY, dz = pz - camera.eyeZ;
  const vx = dx * camera.rx + dy * camera.ry + dz * camera.rz;
  const vy = dx * camera.ux + dy * camera.uy + dz * camera.uz;
  const depth = dx * camera.fx + dy * camera.fy + dz * camera.fz;
  if (!(depth > 1e-3) || !Number.isFinite(depth)) return false;

  const invZ = 1 / depth;
  const invZ2 = invZ * invZ;
  const f = camera.focal;
  const sx = camera.width * 0.5 + f * vx * invZ;
  const sy = camera.height * 0.5 - f * vy * invZ;

  // Rows of the world-space Jacobian of the perspective projection (pixel units).
  const jx0 = f * (camera.rx * invZ - camera.fx * vx * invZ2);
  const jx1 = f * (camera.ry * invZ - camera.fy * vx * invZ2);
  const jx2 = f * (camera.rz * invZ - camera.fz * vx * invZ2);
  const jy0 = -f * (camera.ux * invZ - camera.fx * vy * invZ2);
  const jy1 = -f * (camera.uy * invZ - camera.fy * vy * invZ2);
  const jy2 = -f * (camera.uz * invZ - camera.fz * vy * invZ2);

  const xx = cov[offset], xy = cov[offset + 1], xz = cov[offset + 2];
  const yy = cov[offset + 3], yz = cov[offset + 4], zz = cov[offset + 5];
  const c00 = jx0 * (xx * jx0 + xy * jx1 + xz * jx2)
            + jx1 * (xy * jx0 + yy * jx1 + yz * jx2)
            + jx2 * (xz * jx0 + yz * jx1 + zz * jx2) + lowPass;
  const c01 = jx0 * (xx * jy0 + xy * jy1 + xz * jy2)
            + jx1 * (xy * jy0 + yy * jy1 + yz * jy2)
            + jx2 * (xz * jy0 + yz * jy1 + zz * jy2);
  const c11 = jy0 * (xx * jy0 + xy * jy1 + xz * jy2)
            + jy1 * (xy * jy0 + yy * jy1 + yz * jy2)
            + jy2 * (xz * jy0 + yz * jy1 + zz * jy2) + lowPass;

  const det = c00 * c11 - c01 * c01;
  if (!(det > 1e-12) || !Number.isFinite(det)) return false;
  const invDet = 1 / det;
  const disc = Math.sqrt(Math.max((c00 - c11) * (c00 - c11) + 4 * c01 * c01, 0));
  const maxEigenvalue = 0.5 * (c00 + c11 + disc);
  if (!(maxEigenvalue > 0) || !Number.isFinite(maxEigenvalue)) return false;

  out.sx = sx;
  out.sy = sy;
  out.depth = depth;
  out.a = c11 * invDet;
  out.b = -c01 * invDet;
  out.c = c00 * invDet;
  out.radius = 3 * Math.sqrt(maxEigenvalue);
  return Number.isFinite(Math.fround(sx)) && Number.isFinite(Math.fround(sy))
    && Number.isFinite(Math.fround(out.depth)) && Number.isFinite(Math.fround(out.a))
    && Number.isFinite(Math.fround(out.b)) && Number.isFinite(Math.fround(out.c))
    && Number.isFinite(Math.fround(out.radius));
}
