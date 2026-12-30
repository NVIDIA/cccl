#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>

#include <cuda/iterator>

#include <cstddef>
#include <iostream>
#include <iterator>
#include <string>

// This example computes a run-length code [1] for an array of characters.
//
// [1] http://en.wikipedia.org/wiki/Run-length_encoding

int main()
{
  // input data on the host
  const std::string data = "aaabbbbbcddeeeeeeeeeff";

  // copy input data to the device
  const thrust::device_vector<char> input(data.begin(), data.end());

  // allocate storage for output data and run lengths
  thrust::device_vector<char> output(input.size());
  thrust::device_vector<int> lengths(input.size());

  // print the initial data
  std::cout << "input data:" << '\n';
  thrust::copy(input.begin(), input.end(), std::ostream_iterator<char>(std::cout, ""));
  std::cout << '\n' << '\n';

  // compute run lengths
  const size_t num_runs =
    thrust::reduce_by_key(
      input.begin(),
      input.end(), // input key sequence
      cuda::constant_iterator<int>(1), // input value sequence
      output.begin(), // output key sequence
      lengths.begin() // output value sequence
      )
      .first
    - output.begin(); // compute the output size

  // print the output
  std::cout << "run-length encoded output:" << '\n';
  for (size_t i = 0; i < num_runs; i++)
  {
    std::cout << "(" << output[i] << "," << lengths[i] << ")";
  }
  std::cout << '\n';

  return 0;
}
