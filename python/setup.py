import os
import subprocess
import sys
from setuptools import setup, find_packages, Extension
from setuptools.command.build_ext import build_ext

class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)

class CMakeBuild(build_ext):
    def run(self):
        try:
            subprocess.check_output(["cmake", "--version"])
        except OSError:
            raise RuntimeError("CMake must be installed to build the following extensions: " +
                               ", ".join(e.name for e in self.extensions))

        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        
        # Build in the parent build directory where CMakeLists.txt lives
        cmake_source_dir = os.path.join(ext.sourcedir, "..")
        build_temp = os.path.join(cmake_source_dir, "build")
        
        if not os.path.exists(build_temp):
            os.makedirs(build_temp)

        # Configure CMake
        subprocess.check_call(
            ["cmake", cmake_source_dir], cwd=build_temp
        )
        
        # Build the shared library natively
        subprocess.check_call(
            ["make", "bdna_shared"], cwd=build_temp
        )

setup(
    name="bdna",
    version="2.0.0",
    description="Python bindings for the BDNA AI Runtime - The #1 fastest memory efficient AI Engine",
    author="Advanced Agentic Coding Team",
    packages=find_packages(),
    ext_modules=[CMakeExtension("bdna._bdna_c_ext", sourcedir=".")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
)
