cd utils/nearest_neighbors
python setup.py build_ext --inplace
mkdir -p lib/python
cp *.so lib/python/
cd ../../

cd utils/cpp_wrappers
sh compile_wrappers.sh
cd ../../../