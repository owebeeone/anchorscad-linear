'''
Linear algebra tools for 3D transformations.

This is not a generic 3D matrix library but is designed to work with the limitations of
OpenScad's multmatrix transform function. It will perform all linear non skewing 3D
linear transformations.

Examples:

from linear import *

>>> rotX(90) * GVector([1, 2, 3])
GVector([1.0, -3.0, 2.0, 1.0])

# Because floating point numbers are imprecise, there is an 
# is_approx_equal function to handle the resulting small inexactness.
# Rotation by 90, 3 times is the same as rotating back 90.
>>> (rotX(90) * rotX(90) * rotX(90)).is_approx_equal(rotX(-90))
True

# Rotations are cumulative.
>>> (rotX(90) * rotX(90) * rotX(90) * rotX(90)).is_approx_equal(IDENTITY)
True

# Rotate about an arbitrary axis.
>>> rotV([1, 1, 0], 45) * GVector([0, 0, 1])
GVector([0.4999999999999999, -0.4999999999999999, 0.7071067811865476, 1.0])

'''

import numbers
from math import dist as _dist, hypot as _hypot, isfinite as _isfinite
import numpy as np
from collections.abc import Sequence as _Sequence
from typing import Callable, Tuple, Any, Union, List
from dataclasses import dataclass, MISSING
from abc import ABC, abstractmethod
import builtins


def _field_assign(obj, name, value):
    '''Field assignment that works on frozen objects.'''
    builtins.object.__setattr__(obj, name, value)


# Exceptions for dealing with argument checking.
class BaseException(Exception):
    '''Base exception functionality'''


class ConversionException(BaseException):
    '''Exception for conversion errors.'''


class MatrixShapeError(BaseException):
    '''Thrown when attempting to use a matrix of the wrong dimensions.'''


class MatrixInvalidError(BaseException):
    '''Failed consistency check of GMatrix.'''


class VectorInvalidError(BaseException):
    '''Failed consistency check for GVector.'''
    

def to_radians(degs: float) -> float:
    '''Convert degrees to radians.'''
    return degs * np.pi / 180.0

def to_degrees(radians: float) -> float:
    '''Convert radians to degrees.'''
    return radians * 180.0 / np.pi

def list_of(typ: Callable[[Any], Any], len_min_max: Tuple[int, int] = (3, 3), fill_to_min: Any = MISSING) -> Callable[[Any], list]:
    '''Defines a converter for an iterable to a list of elements of a given type.
    Args:
        typ: The type of list elements.
        len_min_max: A tuple of the (min,max) length, (0, 0) indicates no limits.
        fill_to_min: If the provided list is too short then use this value.
    Returns:
        A function that performs the conversion.
    '''
    description = 'list_of(%s, len_min_max=%r, fill_to_min=%r)' % (
        typ.__name__, len_min_max, fill_to_min)

    def list_converter(value: Any) -> list:
        '''Converts provided value as a list of the given type.
        value: The value to be converted
        '''
        converted_value = []
        for v in value:
            if len_min_max[1] and len(converted_value) >= len_min_max[1]:
                raise ConversionException(
                    'provided length too large, max is %d' % len_min_max[1])
            converted_value.append(typ(v))
        if len_min_max[0] and len(value) < len_min_max[0]:
            if fill_to_min is MISSING:
                raise ConversionException(
                    'provided length (%d) too small and fill_to_min is None, min is %d'
                    % (len(converted_value), len_min_max[0]))
            fill_converted = typ(fill_to_min) if fill_to_min is not None else None
            for _ in range(len_min_max[0] - len(converted_value)):
                converted_value.append(fill_converted)
        return converted_value

    list_converter.__name__ = description
    return list_converter


def strict_float(v: Union[int, float]) -> np.float64:
    '''Converter for a floating point value. Specifically does not allow str.
    Returns a numpy.float64 value.
    '''
    if isinstance(v, str):
        raise TypeError(
            'Was provided a string value but expecting a numeric value')
    return np.float64(v)

LIST_2_FLOAT = list_of(strict_float, len_min_max=(2, 2), fill_to_min=1.0)
LIST_3_FLOAT = list_of(strict_float, len_min_max=(3, 3), fill_to_min=1.0)
LIST_4_FLOAT = list_of(strict_float, len_min_max=(4, 4), fill_to_min=0.0)
LIST_3_4_FLOAT = list_of(strict_float, len_min_max=(3, 4), fill_to_min=None)
LIST_3_4X4_FLOAT = list_of(LIST_4_FLOAT, len_min_max=(3, 4))

_Components = Union[_Sequence[float], np.ndarray]
_VectorInput = Union["GVector", _Components]
_MatrixInput = Union["GMatrix", _Sequence[_Components], np.ndarray]
_Scalar = Union[np.floating, np.integer]


class GVector(object):
    '''A 3D (4x) vector.
    
    GVectors are not general 4 length vectors. The last/4th element is always 1.
    
    '''
    def __init__(self, v: _VectorInput) -> None:
        '''
        Args:
            v: a length 3 or 4 list, iterable, numpy.matrix or numpy.ndarray. The
            If not provided, the last value will be defaulted to 1. If provided it 
            must be 1.
        '''
        self.v = self._validate(v)
        if np.abs(self.v[3] - 1.0) > np.float64(1e-14):
            raise VectorInvalidError(
                'Last value must be 1 (or approx 1) was %f' % self.v[0, 3])

    @classmethod
    def _validate(cls, v):
        if isinstance(v, GVector):
            return v.v.copy()

        elif isinstance(v, np.ndarray):
            if np.shape(v) == (4, ):
                return np.array(v)
            elif np.shape(v) == (3, ):
                return np.append(v, 1.0)
            elif np.shape(v) == (1, 4):
                return np.array(v[0])
            elif np.shape(v) == (4, 1):
                return v.reshape(4)
            elif np.shape(v) == (1, 3):
                return np.append(v[0], 1.0)
            elif np.shape(v) == (3, 1):
                return np.append(v.reshape(3), 1.0)
            else:
                raise MatrixShapeError(
                    'Array supplied is not a 1x4 or 4x4, Shape is %s' %
                    'x'.join(str(n) for n in np.shape(v)))
        else:
            # Converts a len 3 iterable into a len 4 iterable (last elenent defaults to 1) or
            # a len 4 iterable.
            ls = LIST_3_4_FLOAT(v)
            if len(ls) == 3:
                return np.append(ls, 1.0)
            if len(ls) == 4:
                return np.array(ls)
            raise MatrixShapeError(
                'Array supplied is not a 3 or 4 length value, Length is %d' %
                len(v))
            
    def __str__(self):
        return str(self.L)

    def __repr__(self):
        return self.__class__.__name__ + '(' + str(self.L) + ')'

    def __add__(self, other):
        if not isinstance(other, GVector):
            other = GVector(other)
        return GVector(self.A3 + other.A3)

    def __radd__(self, other):
        if not isinstance(other, GVector):
            other = GVector(other)
        return GVector(other.A3 + self.A3)

    def __sub__(self, other):
        if not isinstance(other, GVector):
            other = GVector(other)
        return GVector(self.A3 - other.A3)

    def __rsub__(self, other):
        if not isinstance(other, GVector):
            other = GVector(other)
        return GVector(other.A3 - self.A3)
    
    def __mul__(self, scalar):
        v = strict_float(scalar)
        return GVector(self.A3 * v)

    def __rmul__(self, scalar):
        v = strict_float(scalar)
        return GVector(self.A3 * v)
    
    def __truediv__(self, scalar):
        v = strict_float(scalar)
        return GVector(self.A3 / v)

    def __rtruediv__(self, scalar):
        v = strict_float(scalar)
        return GVector(v / self.A3)
        
    def __neg__(self):
        return GVector(-(self.A3))

    def __pos__(self):
        return GVector(self.v.copy())

    def __getitem__(self, index):
        if isinstance(index, tuple):
            if len(index) == 1:
                return self.v[index]
            return self.v[index]
        elif isinstance(index, slice):
            return self.A[index]
        return self.v[index]

    def __setitem__(self, index, value):
        if isinstance(index, tuple):
            if len(index) == 1:
                self.v[index] = value
            else:
                self.v[index] = value
        else:
            self.v[index] = value

    def __eq__(self, other):
        return isinstance(other, GVector) and np.array_equal(self.v, other.v)

    def __ne__(self, other):
        return not self == other
    
    def __len__(self):
        return np.shape(self.v)[0]

    def dot3D(self, other: 'GVector') -> _Scalar:
        '''
        Returns the dot product being the product of the length of the self and other
        vectors and cos(andgle between the vectors self and other).
        '''
        return np.sum(self.v[0:3] * other.v[0:3])

    def length(self) -> np.floating:
        '''Returns the length of this 3D vector.'''
        return np.sqrt(self.dot3D(self))

    def is_approx_equal(self, other: _VectorInput, error: float = 1.e-12) -> np.bool_:
        '''Returns true of the other vector is approximately equal to this.
        Args:
            other: The value to compare this to.
            error: The allowable size of error to compare equal.
        '''
        return (self - other).length() < error

    @property
    def N(self) -> 'GVector':
        '''
        Returns a new normalized (length 1 same direction) vector.
        '''
        return GVector(self.v[0:3] / self.length())

    def cross3D(self, other: _VectorInput) -> 'GVector':
        '''
        Returns a cross product of this vector and other.
        The resulting vector is perpendicular to both self and other 
        and it's length is the product of the lengths of self and other
        and sin(the angle between self and other).
        '''
        if not isinstance(other, GVector):
            other = GVector(other)
        a = self.v
        b = other.v
        return GVector([
                    a[1]*b[2] - a[2]*b[1],
                    a[2]*b[0] - a[0]*b[2],
                    a[0]*b[1] - a[1]*b[0],
                    1.0])

    @property
    def L(self) -> list[float]:
        '''Returns the Python list equivalent of this vector.'''
        return self.v.tolist()

    @property
    def A(self) -> np.ndarray:
        '''Returns the numpy.array equivalent of this vector.'''
        return self.v

    @property
    def A3(self) -> np.ndarray:
        '''Returns the numpy.array equivalent of this vector's first 3 elements.'''
        return self.v[0:3]
    
    @property
    def A2(self) -> np.ndarray:
        '''Returns the numpy.array equivalent of this vector's first 2 elements.'''
        return self.v[0:2]
    
    @property
    def x(self) -> _Scalar:
        '''Returns the x component of this GVector.'''
        return self.v[0]
    
    @property
    def y(self) -> _Scalar:
        '''Returns the y component of this GVector.'''
        return self.v[1]
    
    @property
    def z(self) -> _Scalar:
        '''Returns the z component of this GVector.'''
        return self.v[2]
    
    def __hash__(self):
        return hash(tuple(self.L))


# GVector for the X axis.
X_AXIS: GVector = GVector([1, 0, 0])

# GVector for the y axis.
Y_AXIS: GVector = GVector([0, 1, 0])

# GVector for the z axis.
Z_AXIS: GVector = GVector([0, 0, 1])

# GVector for the z axis.
ZERO_VEC: GVector = GVector([0, 0, 0])


class GMatrix(object):
    '''A 4x4 matrix for 3D geometric transformations.
    
    This does not perform generic matrix operations. Subtract and add do not 
    follow generic matrix rules. The last row of the matrix is maintained as 
    [0, 0, 0,1].
    '''

    LAST_ROW = np.array([[0., 0., 0., 1.]])

    def __init__(self, v: _MatrixInput) -> None:
        '''
        Args:
          v: A 4x4 or 3x4 numpy.matrix, numpy.ndarray or a list of lists containing 
          or something that can be converted to a 4x4 of floating point numbers.
        '''
        self.m = self._validate(v)
        if self.m[3].tolist() != [0., 0., 0., 1.]:
            raise MatrixInvalidError(
                'Last row of GMatrix must be [0, 0, 0, 1] but found %r.' %
                self.m[3].tolist())

    @classmethod
    def from_zyx_axis(cls, x: _VectorInput, y: _VectorInput, z: _VectorInput) -> 'GMatrix':
        '''Returns rotation only matrix from an x, y and z axis vector.'''
        v3A = [GVector(x).N.A[:3], 
               GVector(y).N.A[:3],
               GVector(z).N.A[:3]]
        return GMatrix(v3A)

    @classmethod
    def _validate(cls, v):
        if isinstance(v, GMatrix):
            return v.m.copy()

        if isinstance(v, np.ndarray):
            shape = np.shape(v)
            if shape == (4, 4):
                return np.array(v)
            elif shape == (3, 4):
                return np.vstack((v, cls.LAST_ROW))
            elif shape == (3, 3):
                return np.vstack((
                    np.hstack((v, np.zeros((3, 1)))),
                    cls.LAST_ROW))
            else:
                raise MatrixShapeError(
                    'Array supplied is not a 4x4 or 3x4, Shape is %s' %
                    'x'.join(str(n) for n in shape))
        else:
            vm = np.array(LIST_3_4X4_FLOAT(v))
            shape = np.shape(vm)
            if shape == (4, 4):
                return vm
            elif np.shape(vm) == (3, 4):
                return np.vstack((vm, cls.LAST_ROW))
            else:
                raise MatrixShapeError(
                    'Matrix supplied is not a 4x4 or 3x4, Shape is %s' %
                    'x'.join(str(n) for n in shape))

    @classmethod
    def _add_last_row(cls, m):
        return np.append(m, cls.LAST_ROW, axis=0)

    def _matrix_text(self):
        return '[\n    ' + ',\n    '.join(str(row) for row in self.L) + ']'

    def __str__(self):
        from ._simplify import shorthand

        return shorthand(self.m) or self._matrix_text()

    def __repr__(self):
        from ._simplify import shorthand

        return shorthand(self.m) or f'{type(self).__name__}({self._matrix_text()})'

    def __mul__(self, other) -> 'GMatrix':
        if isinstance(other, GMatrix):
            return GMatrix(np.matmul(self.m, other.m))
        if isinstance(other, GVector):
            return GVector(np.matmul(self.m, other.v))
        return GMatrix(np.matmul(self.m[:3], other))

    def __rmul__(self, other) -> 'GMatrix':
        if isinstance(other, GMatrix):
            return GMatrix(np.matmul(other.m, self.m))
        if isinstance(other, GVector):
            return GVector(np.matmul(other.v, self.m))
        return GMatrix(other * self.m)

    def __add__(self, other) -> 'GMatrix':
        if isinstance(other, GMatrix):
            return GMatrix(self.m[0:3] + other.m[0:3])
        return GMatrix(self.m[0:3] + GMatrix(other).m[0:3])

    def __radd__(self, other) -> 'GMatrix':
        if isinstance(other, GMatrix):
            return GMatrix(self.m[0:3] + other.m[0:3])
        return GMatrix(self.m[0:3] + GMatrix(other).m[0:3])

    def __sub__(self, other) -> 'GMatrix':
        if isinstance(other, GMatrix):
            return GMatrix(self.m[0:3] - other.m[0:3])
        return GMatrix(self.m[0:3] - GMatrix(other).m[0:3])

    def __rsub__(self, other) -> 'GMatrix':
        if isinstance(other, GMatrix):
            return GMatrix(other.m[0:3] - self.m[0:3])
        return GMatrix(GMatrix(other).m[0:3] - self.m[0:3])

    def __neg__(self) -> 'GMatrix':
        return GMatrix(-self.m[0:3])

    def __pos__(self) -> 'GMatrix':
        return GMatrix(self.m.copy())

    def __invert__(self) -> 'GMatrix':
        return GMatrix(np.linalg.inv(self.m))

    def __getitem__(self, index):
        return self.m[index]

    def __setitem__(self, index, value):
        self.m[index] = value

    def __eq__(self, other):
        return isinstance(other, GMatrix) and np.array_equal(self.m, other.m)

    def __ne__(self, other):
        return not self == other
    
    def descale(self) -> 'GMatrix':
        """Remove stretch using the orthogonal polar factor, retaining reflections."""
        basis = self.m[:3, :3]
        left, values, right_t = np.linalg.svd(basis)
        if values[-1] <= values[0] * 3 * np.finfo(values.dtype).eps:
            raise MatrixInvalidError("Cannot recover orientation from a collapsed axis")
        result = self.m.astype(float)
        result[:3, :3] = left @ right_t
        return GMatrix(result)

    def length(self) -> np.floating:
        '''Returns the Euclidian length of all components in the matrix.'''
        return np.linalg.norm(self.m[0:3])

    def is_approx_equal(self, other: _MatrixInput, error: float = 1.e-12) -> np.bool_:
        return (self - other).length() < error

    def copy(self) -> 'GMatrix':
        return GMatrix(self)
    
    def get_translation(self) -> GVector:
        return GVector(self.m[:, 3])
    
    def get_rotation(self) -> 'GMatrix':
        return GMatrix(self.A[0:3,0:3])
    
    def get_axis(self, index: int) -> GVector:
        v = self.A[index]
        return GVector(v[0:3])

    @property
    def I(self) -> 'GMatrix':  # noqa: E743
        '''Returns the inverted matrix.
        i.e.
           M.I * M == IDENTITY
        '''
        return GMatrix(np.linalg.inv(self.m))

    @property
    def L(self) -> List:
        '''Returns the Python list equivalent of this matrix.'''
        return self.m.tolist()

    @property
    def A(self) -> np.array:
        '''Returns the numpy.array equivalent of this matrix.'''
        return self.m
    
    @property
    def A2(self) -> np.array:
        '''Returns the numpy.array equivalent of the 2x2 upper left rotation 
        components of this matrix.'''
        return self.m[0:2, 0:2]
    
    @property
    def N(self) -> 'GMatrix':
        '''Returns a de-scaled (normalized) matrix.'''
        return self.descale()
    
    def __hash__(self) -> int:
        return hash(tuple(tuple(x) for x in self.A))


# The identity matrix.
IDENTITY: GMatrix = GMatrix([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]])

# Mirrors the X axis.
MIRROR_X: GMatrix = GMatrix([
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]])

# Mirrors the Y axis.
MIRROR_Y: GMatrix = GMatrix([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]])

# Mirrors the Z axis.
MIRROR_Z: GMatrix = GMatrix([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]])

def clean(v: float, epsilon: float=1.e-13) -> float:
    '''Clean rounding errors for zeros.'''
    if np.abs(v) < epsilon:
        return 0.
    return v

def clean_equal(v1: float, v2: float, epsilon: float=1.e-13) -> float:
    '''Clean rounding errors for zeros.'''
    if np.abs(v1 - v2) < epsilon:
        return True
    return False

@dataclass(frozen=True, eq=False)
class Angle(ABC):
    """Signed angles compare and hash by degrees rounded to 11 decimal places.

    Full turns are retained. Sine/cosine pairs use the principal atan2 value.
    """

    @abstractmethod
    def radians(self) -> float:
        '''Returns the angle in radians.'''
        pass
    
    def degrees(self) -> float:
        '''Returns the angle in degrees.'''
        return to_degrees(self.radians())
    
    @abstractmethod
    def sinr_cosr(self) -> np.ndarray:
        '''Returns the sin and cosine of the angle.'''
        pass
    
    def cosr_sinr(self) -> np.ndarray:
        '''Returns the cosine and sine of the angle.'''
        return self.sinr_cosr()[::-1]
    
    @abstractmethod
    def inv(self) -> 'Angle':
        '''Returns the inverse of the angle.'''
        pass
    
    def pos_radians(self) -> float:
        '''Returns the angle in radians as a positive value.'''
        return self.radians() % np.pi
    
    @property
    def rotX(self) -> GMatrix:
        '''Returns a GMatrix that causes a rotation about X for the angle.'''
        sinr_cosr = self.sinr_cosr()
        return rotXSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    
    @property
    def rotY(self) -> GMatrix:
        '''Returns a GMatrix that causes a rotation about Y for the angle.'''
        sinr_cosr = self.sinr_cosr()
        return rotYSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    
    @property
    def rotZ(self) -> GMatrix:
        '''Returns a GMatrix that causes a rotation about Z for the angle.'''
        sinr_cosr = self.sinr_cosr()
        return rotZSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    
    def rotV(self, v: GVector) -> GMatrix:
        '''Returns a GMatrix that causes a rotation about the given vector for the angle.'''
        sinr_cosr = self.sinr_cosr()
        return rotVSinCos(v, clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    
    def __add__(self, other: 'Angle') -> 'Angle':
        '''Adds two angles.'''
        return AngleRadians(self.radians() + other.radians())
    
    def __sub__(self, other: 'Angle') -> 'Angle':
        '''Subtracts two angles.'''
        return AngleRadians(self.radians() - other.radians())
    
    def __mul__(self, scalar: float) -> 'Angle':
        '''Multiplies the angle by a scalar.'''
        return AngleRadians(self.radians() * scalar)
    
    def __truediv__(self, scalar: float) -> 'Angle':
        '''Divides the angle by a scalar.'''
        return AngleRadians(self.radians() / scalar)
    
    def __neg__(self) -> 'Angle':
        '''Returns the negative of the angle.'''
        return AngleRadians(-self.radians())
    
    @abstractmethod
    def __bool__(self) -> bool:
        '''Returns False if the angle is 0, True otherwise.'''
        pass
    
    def _key(self):
        # One transitive comparison across units. Keep signed sweep turns.
        # Sine/cosine pairs represent the principal angle returned by atan2.
        return round(float(self.degrees()), 11)

    def __eq__(self, other):
        if not isinstance(other, Angle):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def sweepRadians(self, positive_dir: bool, non_zero:bool = True) -> float:
        '''Returns the sweep angle in the positive or negative direction.
        Args:
            positive_dir: If True, the angle is in the positive direction and the
                the returned value will be converted to an equivalent positive angle.
                If negative, the angle is in the negative direction and the returned
                value will be converted to an equivalent negative angle.
            non_zero: If True and the angle is zero, then the a single full revolution
                will be returned in the direction specified by positive_dir.
        '''
        radians = self.radians()
        if non_zero and np.abs(radians) < 1.e-13:
            return 2 * np.pi if positive_dir else -2 * np.pi 
        if positive_dir:
            if radians >= 0:
                return radians
            n = radians // (2 * np.pi)
            return radians - 2 * np.pi * (2 * n + 1)            
        
        # Negative direction.
        if radians <= 0:
            return radians
        n = radians // (2 * np.pi)
        return radians - 2 * np.pi * (2 * n + 1)


@dataclass(frozen=True, eq=False)
class AngleDegrees(Angle):
    degrees_v: float
    
    def __post_init__(self):
        # Ensure that the value is numeric.
        assert not isinstance(self.degrees_v, Angle), 'degrees should be a numeric value not Angle.'
    
    def radians(self) -> float:
        return to_radians(self.degrees_v)
    
    def degrees(self) -> float:
        return self.degrees_v
    
    def sinr_cosr(self) -> np.ndarray:
        radians_v = self.radians()
        return np.array((np.sin(radians_v), np.cos(radians_v)))
    
    def inv(self) -> 'AngleDegrees':
        return AngleDegrees(-self.degrees_v)
    
    def __repr__(self) -> str:
        return f'angle({self.degrees_v})'
    
    def __neg__(self) -> 'AngleDegrees':
        return AngleDegrees(-self.degrees_v)

    def __bool__(self) -> bool:
        return not clean_equal(self.degrees_v, 0.0)
    
    def __add__(self, other: 'Angle') -> 'Angle':
        '''Adds two angles.'''
        return AngleDegrees(self.degrees() + other.degrees())
    
    def __sub__(self, other: Angle) -> str:
        '''Returns subtraction of angles.'''
        return AngleDegrees(self.degrees() - other.degrees())
    

@dataclass(frozen=True, eq=False)
class AngleRadians(Angle):
    radians_v: float

    def radians(self) -> float:
        return self.radians_v
    
    def degrees(self) -> float:
        return to_degrees(self.radians_v)
    
    def sinr_cosr(self) -> Tuple[float, float]:
        return np.array((np.sin(self.radians_v), np.cos(self.radians_v)))
    
    def inv(self) -> 'AngleRadians':
        return AngleRadians(-self.radians_v)
    
    def __repr__(self) -> str:
        return f'angle(radians={self.radians_v})'
    
    def __bool__(self) -> bool:
        return not clean_equal(self.radians_v, 0.0)
    

@dataclass(frozen=True, eq=False)
class AngleSinCos(Angle):
    sinr_cosr_v: Tuple[float, float]

    def __post_init__(self):
        # Even a read-only array permits metadata changes. Own immutable scalars.
        sine, cosine = self.sinr_cosr_v
        _field_assign(self, 'sinr_cosr_v', (float(sine), float(cosine)))

    def radians(self) -> float:
        return np.arctan2(self.sinr_cosr_v[0], self.sinr_cosr_v[1])
    
    def degrees(self) -> float:
        return to_degrees(self.radians())
    
    def sinr_cosr(self) -> np.ndarray:
        return np.frombuffer(np.asarray(self.sinr_cosr_v).tobytes(), dtype=float)
    
    def inv(self) -> 'AngleSinCos':
        return AngleSinCos((-self.sinr_cosr_v[0], self.sinr_cosr_v[1]))
    
    def __repr__(self) -> str:
        return f'angle(sinr_cosr={self.sinr_cosr_v})'
    
    def __bool__(self) -> bool:
        return not (clean_equal(self.sinr_cosr_v[0], 0.0) and clean_equal(self.sinr_cosr_v[1], 1.0))
    
    def __add__(self, other: Angle) -> Angle:
        '''Adds two angles.'''
        if isinstance(other, AngleSinCos):
            return AngleSinCos(
                (self.sinr_cosr_v[0] * other.sinr_cosr_v[1] 
                    + other.sinr_cosr_v[0] * self.sinr_cosr_v[1],
                self.sinr_cosr_v[1] * other.sinr_cosr_v[1] 
                    - self.sinr_cosr_v[0] * other.sinr_cosr_v[0])) 
        return super().__add__(other)
    
         
    def __neg__(self) -> 'Angle':
        '''Returns the negative of the angle.'''
        return AngleSinCos((-self.sinr_cosr_v[0], self.sinr_cosr_v[1]))
    
    def __sub__(self, other: 'Angle') -> str:
        '''Returns subtraction of angles.'''
        return self.__add__(-other)
    

def angle(degrees: Union[Angle, float, None]=0, 
          radians: Union[float, None]=None, 
          sinr_cosr: Union[Tuple[float, float], None]=None,
          cosr_sinr: Union[Tuple[float, float], None]=None,
          angle: Union[Angle, numbers.Number, None]=None, 
          direction: Union[GVector, Tuple[float], None]=None) -> Angle:
    '''Returns an Angle object for the given angle in degrees, radians, cos/sin parn,
    sin/cos pair, angle or a direction vector.
    
    Only one of angle, direction, sinr_cosr or radians, degrees is used in the order
    stated here.
    
    This is the preferred way to pass an angle as it is less verbose than having to
    accept radians, degrees, sinr_cosr or any other units in the function signature.
    
    Passing degrees, radians, sinr_cosr to functions is considered deprecated.
    '''
    if angle is not None:
        if isinstance(angle, Angle):
            return angle
        if isinstance(angle, numbers.Number):
            return AngleDegrees(angle)
    if direction is not None:
        if isinstance(direction, GVector):
            darray = direction.A[:2]
        else:
            darray = np.array(direction[:2])
        darray2 = darray * darray
        d_cosr_sinr = darray / np.sqrt(darray2.sum())
        return AngleSinCos(d_cosr_sinr[::-1])
    if cosr_sinr is not None:
        return AngleSinCos(cosr_sinr[::-1])
    if sinr_cosr is not None:
        return AngleSinCos(sinr_cosr)
    if radians is None:
        if isinstance(degrees, Angle):
            return degrees
        if degrees is None:
            degrees = 0
        return AngleDegrees(degrees)
    return AngleRadians(radians)


def inv_rot(rot_func: Callable[..., GMatrix], 
            degrees: Union[Angle, numbers.Number, None]=0, 
            radians: Union[float, None]=None, 
            sinr_cosr: Union[Tuple[float, float], None]=None, 
            angle: Union[Angle, numbers.Number, None]=None) -> GMatrix:
    '''Returns the result of calling the rotation function, rot_func, with the
    inverse of the rotation angle.
    
    Args:
        rot_func: A function that returns a GMatrix for a given rotation.
        degrees: The rotation angle in degrees.
        radians: The rotation angle in radians.
        sinr_cosr: A tuple containing the sine and cosine of the rotation angle.
        angle: An Angle object.
    '''
    if angle is not None:
        if isinstance(angle, Angle):
            return rot_func(angle=angle.inv())
        return rot_func(degrees=-angle)
    if sinr_cosr:
        return rot_func(sinr_cosr=(-sinr_cosr[0], sinr_cosr[1]))
    if radians is None:
        if isinstance(degrees, Angle):
            return rot_func(degrees=degrees.inv())
        return rot_func(degrees=-degrees)
    return rot_func(radians=-radians)


def angle_to_radians(degrees: Union[Angle, numbers.Number, None]=0, 
            radians: Union[float, None]=None, 
            sinr_cosr: Union[Tuple[float, float], None]=None, 
            angle: Union[Angle, numbers.Number, None]=None) -> float:
    '''Returns the angle in radians for the given angle in degrees, radians or sin/cos pair.
    Only one of sinr_cosr or radians or degrees is used in the order
    stated here.
    '''
    if angle is not None:
        if isinstance(angle, Angle):
            return angle.radians()
        return to_radians(angle)
    if sinr_cosr is not None:
        return np.arctan2(sinr_cosr[0], sinr_cosr[1])
    if radians is None:
        if isinstance(degrees, Angle):
            return degrees.radians()
        return to_radians(degrees)
    return radians

    
def rotation_to_str(degrees: Union[Angle, numbers.Number, None]=90, 
         radians: Union[float, None]=None, 
         sinr_cosr: Union[Tuple[float, float], None]=None, 
         angle: Union[Angle, numbers.Number, None]=None, 
         prefix: str='') -> str:
    '''Returns a string indicating the selected rotation method. This is used
    for logging and debugging.'''
    if angle is not None:
        return f'{prefix}angle={angle}'
    if sinr_cosr:
        return f'{prefix}sinr_cosr={sinr_cosr}'
    if radians is None:
        return f'{prefix}degrees={degrees}'
    return f'{prefix}radians={radians}'


def rotZ(degrees: Union[Angle, numbers.Number, None]=90, 
         radians: Union[float, None]=None, 
         sinr_cosr: Union[Tuple[float, float], None]=None, 
         angle: Union[Angle, numbers.Number, None]=None) -> GMatrix:
    '''Returns a GMatrix that causes a rotation about Z given an angle
    either in degrees, radians or a sin/cos pair.
    Only one of sinr_cosr or radians or degrees is used in the order
    stated here.'''
    if angle is not None:
        sinr_cosr = angle.sinr_cosr()
        return rotZSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    if sinr_cosr is not None:
        return rotZSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    if radians is None:
        if isinstance(degrees, Angle):
            sinr_cosr = degrees.sinr_cosr()
            return rotZSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
        radians = to_radians(degrees)
    cosr = clean(np.cos(radians))
    sinr = clean(np.sin(radians))
    return rotZSinCos(sinr, cosr)

def rotZSinCos(sinr: float, cosr: float) -> GMatrix:
    '''Returns a GMatrix that causes a rotation about Z for the given sin/cos pair.'''
    return GMatrix(np.array([[cosr, -sinr, 0.0, 0], 
                              [sinr, cosr, 0, 0], 
                              [0, 0, 1, 0], 
                              [0, 0, 0, 1]]))
ROTZ_90: GMatrix = rotZ(90)
ROTZ_180: GMatrix = rotZ(180)
ROTZ_270: GMatrix = rotZ(-90)

def rotX(degrees: Union[Angle, numbers.Number, None]=90, 
         radians: Union[float, None]=None, 
         sinr_cosr: Union[Tuple[float, float], None]=None, 
         angle: Union[Angle, numbers.Number, None]=None) -> GMatrix:
    '''Returns a GMatrix that causes a rotation about X given an angle
    either in degrees, radians or a sin/cos pair.
    Only one of sinr_cosr or radians or degrees is used in the order
    stated here.
    '''
    if angle is not None:
        sinr_cosr = angle.sinr_cosr()
        return rotXSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    if sinr_cosr:
        return rotXSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    if radians is None:
        if isinstance(degrees, Angle):
            sinr_cosr = degrees.sinr_cosr()
            return rotXSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
        radians = to_radians(degrees)
    cosr = clean(np.cos(radians))
    sinr = clean(np.sin(radians))
    return rotXSinCos(sinr, cosr)
    
def rotXSinCos(sinr: float, cosr: float) -> GMatrix:
    '''Returns a Gmatrix for a rotation about the X axis given a sin/cos pair.'''
    return GMatrix(np.array([[1.0, 0, 0, 0], 
                              [0, cosr, -sinr, 0], 
                              [0, sinr, cosr, 0], 
                              [0, 0, 0, 1]]))
ROTX_90: GMatrix = rotX(90)
ROTX_180: GMatrix = rotX(180)
ROTX_270: GMatrix = rotX(-90)
    
def rotY(degrees: Union[Angle, numbers.Number, None]=90, 
         radians: Union[float, None]=None, 
         sinr_cosr: Union[Tuple[float, float], None]=None, 
         angle: Union[Angle, numbers.Number, None]=None) -> GMatrix:
    '''Returns a GMatrix that causes a rotation about Y given an angle
    either in degrees, radians or a sin/cos pair.
    Only one of sinr_cosr or radians or degrees is used in the order
    stated here.'''
    if angle is not None:
        sinr_cosr = angle.sinr_cosr()
        return rotYSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    if sinr_cosr:
        return rotYSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    '''Returns a GMatrix that causes a rotation about Y a given number of degrees.'''
    if radians is None:
        if isinstance(degrees, Angle):
            sinr_cosr = degrees.sinr_cosr()
            return rotYSinCos(clean(sinr_cosr[0]), clean(sinr_cosr[1]))
        radians = to_radians(degrees)
    cosr = clean(np.cos(radians))
    sinr = clean(np.sin(radians))
    return rotYSinCos(sinr, cosr)
    
def rotYSinCos(sinr: float, cosr: float) -> GMatrix:
    return GMatrix(np.array([[cosr, 0.0, sinr, 0], 
                              [0, 1, 0, 0],
                              [-sinr, 0, cosr, 0], 
                              [0, 0, 0, 1]]))
ROTY_90: GMatrix = rotY(90)
ROTY_180: GMatrix = rotY(180)
ROTY_270: GMatrix = rotY(-90)
    

def normalize(v: _VectorInput) -> GVector:
    '''Returns the normalised value of vector v.'''
    if not isinstance(v, GVector):
        v = GVector(v)
    return v.N

def rotVSinCos(v: Union[GVector, Tuple[float, float, float]], 
               sinr: float, 
               cosr: float) -> GMatrix:
    '''Returns a GMatrix that causes a rotation about an axis vector v the 
    given sin and cos of the rotation angle.'''
    u = normalize(v)
    ux = u.x
    uy = u.y
    uz = u.z
    u2 = u.A * u.A
    ux2 = u2[0]
    uy2 = u2[1]
    uz2 = u2[2]
    uxz = ux * uz
    uxy = ux * uy
    uyz = uy * uz
    lcosr = 1 - cosr
    return GMatrix(np.array(
        [[cosr + ux2 * lcosr, uxy * lcosr - uz * sinr, uxz * lcosr + uy * sinr, 0],
         [uxy * lcosr + uz * sinr, cosr + uy2 * lcosr, uyz * lcosr - ux * sinr, 0],
         [uxz * lcosr - uy * sinr, uyz * lcosr + ux * sinr, cosr + uz2 * lcosr, 0],
         [0.0, 0, 0, 1]]))


def rotV(v: Union[GVector, Tuple[float, float, float]],
         degrees: Union[Angle, numbers.Number, None]=90, 
         radians: Union[float, None]=None, 
         sinr_cosr: Union[Tuple[float, float], None]=None, 
         angle: Union[Angle, numbers.Number, None]=None) -> GMatrix:
    '''Returns a GMatrix that causes a rotation about the vector v given 
    an angle either in degrees, radians or a sin/cos pair.
    Only one of sinr_cosr or radians or degrees is used in the order
    stated here.'''
    if angle is not None:
        sinr_cosr = angle.sinr_cosr()
        return rotVSinCos(v, clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    if sinr_cosr:
        return rotVSinCos(v, clean(sinr_cosr[0]), clean(sinr_cosr[1]))
    if radians is None:
        if isinstance(degrees, Angle):
            sinr_cosr = degrees.sinr_cosr()
            return rotVSinCos(v, clean(sinr_cosr[0]), clean(sinr_cosr[1]))
        radians = to_radians(degrees)
    cosr = clean(np.cos(radians))
    sinr = clean(np.sin(radians))
    return rotVSinCos(v, sinr, cosr)

ROTV111_240: GMatrix =GMatrix([
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]])

ROTV111_120: GMatrix =GMatrix([
    [0.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]])

def scale(s: Union[float, _Components]) -> GMatrix:
    '''Returns a GMatrix that scales by a vector [x,y,z] scalars or [s,s,s].'''
    try:
        v = LIST_3_FLOAT(s)
    except TypeError:
        v = LIST_3_FLOAT([s, s, s])
    
    return GMatrix(
        np.array([[v[0], 0.0, 0, 0], [0, v[1], 0, 0], [0, 0, v[2], 0], [0, 0, 0, 1]]))

def translate(v: GVector) -> GMatrix:
    '''Returns GMatrix that translates by the given vector.'''
    if not isinstance(v, GVector):
        v = GVector(v)
    return GMatrix(np.array(
        [[1., 0, 0, v.x], [0, 1, 0, v.y], [0, 0, 1, v.z], [0, 0, 0, 1]]))
    
def tranX(v: float) -> GMatrix:
    return translate([v, 0, 0])

def tranY(v: float) -> GMatrix:
    return translate([0, v, 0])

def tranZ(v: float) -> GMatrix:
    return translate([0, 0, v])

def rot_to_V(from_v: GVector, to_v: GVector) -> GMatrix:
    '''Computes the rotation so that transformation from from_v becomes 
    parallel to to_v'''
    if not isinstance(from_v, GVector):
        from_v = GVector(from_v)
    if not isinstance(to_v, GVector):
        to_v = GVector(to_v)

    from_vn = from_v.N
    to_vn = to_v.N

    cross = from_vn.cross3D(to_vn)
    sinr = cross.length()
    cosr = from_vn.dot3D(to_vn)
    if sinr < 1e-12:
        if cosr >= 0:
            return IDENTITY.copy()
        # A half-turn has no unique axis. Pick a stable perpendicular.
        basis = (X_AXIS, Y_AXIS, Z_AXIS)[np.argmin(np.abs(from_vn.A[:3]))]
        return rotVSinCos(from_vn.cross3D(basis), 0., -1.)

    return rotVSinCos(cross, sinr, cosr)

def _unit_direction(value):
    vector = value if isinstance(value, GVector) else GVector(value)
    xyz = vector.A[:3]
    largest = np.max(np.abs(xyz))
    if not np.isfinite(largest) or largest == 0:
        raise VectorInvalidError("Plane alignment requires finite nonzero directions")
    return GVector(xyz / largest).N


def rotAlign(preserve_axis: GVector, align_preserve_axis: GVector, plane_axis: GVector) -> GMatrix:
    """Roll about preserve_axis to put the transverse alignment axis in the plane.

    Choose the shortest roll, breaking a quarter-turn tie in the positive
    direction about preserve_axis. An unconstrained roll leaves the frame alone.
    """
    span = _unit_direction(preserve_axis)
    axis = _unit_direction(align_preserve_axis)
    normal = _unit_direction(plane_axis)
    side = span.cross3D(axis)
    if side.length() < 1e-12:
        # The alignment axis has no transverse component to orient.
        return IDENTITY.copy()

    side = side.N
    transverse = side.cross3D(span)
    # Solve normal dot (transverse * cos + side * sin) == 0.
    x = normal.dot3D(transverse)
    y = normal.dot3D(side)
    if abs(x) < 1e-12:
        return IDENTITY.copy()
    if abs(y) < 1e-12:
        return rotVSinCos(span, 1., 0.)
    length = np.hypot(x, y)
    return rotVSinCos(span, -np.sign(y) * x / length, abs(y) / length)


def rotToPlane(v: _VectorInput, plane_normal: _VectorInput) -> GMatrix:
    """Rotate a direction onto a plane, choosing a stable tangent at either pole."""
    direction = _unit_direction(v)
    normal = _unit_direction(plane_normal)
    dot = normal.dot3D(direction)
    if abs(dot) < 1e-12:
        return IDENTITY.copy()
    cross = normal.cross3D(direction)
    length = cross.length()
    if length < 1e-12:
        basis = (X_AXIS, Y_AXIS, Z_AXIS)[np.argmin(np.abs(normal.A[:3]))]
        return rotVSinCos(normal.cross3D(basis), np.sign(dot), 0.)
    return rotVSinCos(cross, dot, length)


def mirror(axis: GVector) -> GMatrix:
    '''Mirror at the origin about any plane. The axis provided is the normal to the mirror plane.
    '''
    axis = normalize(axis)
    dotx = X_AXIS.dot3D(axis)
    # Use one of the predefined mirror matricies, We first have to choose one that is
    # not colinear so we don't break rotV with a zero length cross vector.
    if abs(dotx) > 0.5:
        # closer to X axis than Y axis so pick Y axis mirror.
        ref_axis = Y_AXIS
        mm = MIRROR_Y
    else:
        # closer to Y axis so pick X axis.
        ref_axis = X_AXIS
        mm = MIRROR_X
    # Finds a rotation matrix that will rotate from the given axis to the reference axis.
    m = rot_to_V(axis, ref_axis)
    # Chain the matrix multiplications so we first rotate to the plane then mirror and
    # then rotate back to the original frame of reference.
    return m.I * mm * m

# For unit directions these tests measure the sine of the angle between
# planes, or between a line and a plane. Never threshold a world distance.
_PARALLEL_SINE = 1e-12


def _cross3(a, b):
    """Cross product for one pair of 3-vectors, without NumPy axis dispatch."""
    return np.array((a[1]*b[2] - a[2]*b[1],
                     a[2]*b[0] - a[0]*b[2],
                     a[0]*b[1] - a[1]*b[0]))


def _unit3(v):
    length = _hypot(*v)
    if not length or not _isfinite(length):
        raise MatrixInvalidError("Intersection requires finite, nonzero frame axes")
    return v / length


def _sheared_normal(frame):
    """Recover the XY normal when cancellation would amplify rounding error."""
    from fractions import Fraction

    # Preserve the original binary inputs exactly. Normalizing each axis
    # first would already lose the small difference that defines this plane.
    x, y = (np.array([Fraction(float(v)) for v in frame[:3, i]]) for i in (0, 1))
    normal = _cross3(x, y)
    # Compare squared sines without taking roots or overflowing a float.
    if normal @ normal <= Fraction(_PARALLEL_SINE)**2 * (x @ x) * (y @ y):
        raise MatrixInvalidError("Plane X and Y directions are numerically collinear")
    # Bound every component by one before returning to floating point.
    largest = max(abs(v) for v in normal)
    return _unit3(np.array([float(v / largest) for v in normal]))


def _plane_axes(frame):
    """Return the oriented unit normal and handedness of a plane frame."""
    # Normalize before crossing so changing units cannot square a large
    # or small scale. Under shear the Z column need not be perpendicular.
    x, y, z = (_unit3(frame[:3, i]) for i in range(3))
    normal = _cross3(x, y)
    length = _hypot(*normal)
    # Keep rounding amplification below roughly 100x in the fast path.
    # This switch affects precision only, not the parallelism cutoff.
    normal = _sheared_normal(frame) if length < .01 else normal / length
    orientation = normal @ z
    if abs(orientation) <= _PARALLEL_SINE:
        raise MatrixInvalidError("Plane Z direction lies in its XY plane")
    # Match the positive side of local Z even in a reflected frame.
    return (-normal, -1) if orientation < 0 else (normal, 1)


def _intersection_array(frame):
    values = np.asarray(frame.A, dtype=float)
    if not np.isfinite(values).all():
        raise MatrixInvalidError("Intersection requires a finite frame")
    return values


def plane_intersect(planeA: GMatrix, planeB: GMatrix) -> GMatrix | None:
    """Return the oriented intersection of two local XY planes.

    The origin is the point on the intersection nearest A's origin.
    Local Z follows the line, Y opposes A's normal and handedness follows A.
    Return None for coincident or parallel planes (angle sine <= 1e-12).
    """
    a, b = _intersection_array(planeA), _intersection_array(planeB)
    normal_a, sign = _plane_axes(a)
    normal_b, _ = _plane_axes(b)

    # Crossing B with A fixes the direction of the line. Near parallelism,
    # subtract the common component before crossing to avoid cancellation
    # between nearly equal products. Adding a multiple of A leaves B x A
    # unchanged. Only use the subtraction for almost parallel normals.
    dot = normal_b @ normal_a
    if abs(dot) > .999:
        normal_delta = normal_b - (normal_a if dot > 0 else -normal_a)
    else:
        normal_delta = normal_b
    z = _cross3(normal_delta, normal_a)
    sine = _hypot(*z)
    if sine <= _PARALLEL_SINE:
        return None
    z *= sign / sine
    y = -normal_a
    x = sign * _cross3(y, z)

    # X is tangent to A and perpendicular to the intersection line. Move
    # along X by t until B's plane equation nB . (pA + t*x - pB) = 0.
    # nB . x = -sine by construction. Reuse it instead of recomputing a
    # small dot product. Subtract origins first to remove common offsets.
    start = a[:3, 3]
    t = (normal_b @ (start - b[:3, 3])) / sine
    result = np.eye(4)
    result[:3, 0], result[:3, 1], result[:3, 2] = x, y, z
    result[:3, 3] = start + t * x
    if not np.isfinite(result[:3, 3]).all():
        raise MatrixInvalidError("Plane intersection exceeds floating-point range")
    return GMatrix(result)


def plane_line_intersect(plane_in: GMatrix, line_in: GMatrix) -> GMatrix | None:
    """Intersect the plane's local XY plane with the line's local Z axis.

    Preserve the entire line basis and move its origin to the intersection.
    Return None if the line lies in or is parallel to the plane (angle
    sine <= 1e-12).
    """
    plane, line = _intersection_array(plane_in), _intersection_array(line_in)
    normal, _ = _plane_axes(plane)
    direction = _unit3(line[:3, 2])
    # The dot product is the signed change in plane distance per unit
    # travel along the line. A zero rate gives no unique intersection.
    rate = normal @ direction
    if abs(rate) <= _PARALLEL_SINE:
        return None

    start = line[:3, 3]
    t = (normal @ (plane[:3, 3] - start)) / rate
    result = GMatrix(line)  # Own a floating-point copy, even for integer input.
    result.A[:3, 3] = start + t * direction
    if not np.isfinite(result.A[:3, 3]).all():
        raise MatrixInvalidError("Line intersection exceeds floating-point range")
    return result


def _checked_distance(value):
    """Keep the original absolute zero cleanup for both distance APIs."""
    if not _isfinite(value):
        raise MatrixInvalidError("Distance requires finite coordinates and a finite result")
    return 0. if abs(value) < 1e-20 else float(value)


def distance_between(pointA: GMatrix, pointB: GMatrix) -> float:
    """Return the Euclidean distance between origins, ignoring orientation."""
    # math.dist uses a scaled norm. Squaring large differences directly
    # can overflow even when the distance itself is representable.
    a, b = pointA.A[:3, 3], pointB.A[:3, 3]
    if a.dtype.kind in "iu" or b.dtype.kind in "iu":
        # Keep integer differences smaller than the float spacing at the
        # original coordinates. Python integers also avoid fixed-width wrap.
        from fractions import Fraction
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise MatrixInvalidError("Point origins must be finite")
        pairs = zip(a.tolist(), b.tolist())
        return _checked_distance(_hypot(*(Fraction(x) - Fraction(y) for x, y in pairs)))
    return _checked_distance(_dist(a, b))


def _precise_plane_distance(point, frame, sign):
    """Recover a small signed offset lost between large tangential terms."""
    from fractions import Fraction

    # Recompute the scalar triple product from the original coordinates.
    # Summing rounded projections more accurately would not recover bits
    # already lost when subtracting the origins or normalizing the normal.
    def exact(v):
        return np.array([Fraction(x) for x in v.tolist()])

    xy = _cross3(exact(frame[:3, 0]), exact(frame[:3, 1]))
    numerator = xy @ (exact(point) - exact(frame[:3, 3]))
    largest = max(abs(v) for v in xy)
    scaled_length = _hypot(*(float(v / largest) for v in xy))
    try:
        return sign * float(numerator / largest / Fraction(scaled_length))
    except OverflowError as error:
        raise MatrixInvalidError("Plane distance exceeds floating-point range") from error


def distance_between_point_plane(point: GMatrix, plane: GMatrix) -> float:
    """Signed world distance from a point frame's origin to a plane frame's XY plane.

    Positive on the local +Z side, including for reflected frames. A collapsed
    plane has no well-defined oriented normal and raises MatrixInvalidError.
    """
    position = point.A[:3, 3]
    original = plane.A
    frame = np.asarray(original, dtype=float)
    if not np.isfinite(frame).all():
        raise MatrixInvalidError("Plane frame must be finite")
    if not np.isfinite(position).all():
        raise MatrixInvalidError("Point origin must be finite")
    try:
        normal, sign = _plane_axes(frame)
    except MatrixInvalidError:
        # Finite columns may have lengths beyond float range. Halving only
        # those columns bounds their norms without changing their directions.
        huge = np.max(np.abs(frame[:3, :3]), axis=0) > np.finfo(float).max / 2
        if not huge.any():
            raise
        scaled = frame.copy()
        scaled[:3, :3][:, huge] *= 0.5
        normal, sign = _plane_axes(scaled)
    if original.dtype.kind in "iu" or position.dtype.kind in "iu":
        return _checked_distance(_precise_plane_distance(position, original, sign))

    # Project a single displacement. Projecting both world positions first
    # would discard small separations far from the coordinate origin.
    with np.errstate(over="ignore", invalid="ignore"):
        delta = position - frame[:3, 3]
        distance = normal @ delta

    # Nearly tangent displacements can cancel even after recentering.
    # Reserve exact products for severe cancellation or intermediate overflow.
    # A tiny tilt can underflow during normalization yet matter over a
    # large displacement, even if the unit normal looks axis-aligned.
    if not _isfinite(distance) or abs(distance) < 1e-6 * _hypot(*delta):
        distance = _precise_plane_distance(position, frame, sign)
    return _checked_distance(distance)
