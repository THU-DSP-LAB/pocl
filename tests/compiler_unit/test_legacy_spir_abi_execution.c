#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(Call) check((Call), #Call)

typedef struct {
  cl_device_id device;
  cl_context context;
  cl_command_queue queue;
} test_opencl;

static void require(int condition, const char *message) {
  if (!condition) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
  }
}

static void check(cl_int status, const char *operation) {
  if (status != CL_SUCCESS)
    fprintf(stderr, "%s returned %d\n", operation, status);
  require(status == CL_SUCCESS, "Unexpected OpenCL status");
}

static cl_program load_program(const test_opencl *test, const char *path) {
  FILE *file = fopen(path, "rb");
  require(file != NULL, path);
  require(fseek(file, 0, SEEK_END) == 0, "Could not seek to file end");
  long end = ftell(file);
  require(end > 0, "Empty bitcode file");
  rewind(file);
  size_t size = (size_t)end;
  unsigned char *bytes = malloc(size);
  require(bytes != NULL, "Could not allocate bitcode buffer");
  require(fread(bytes, 1, size, file) == size, "Could not read bitcode");
  require(fclose(file) == 0, "Could not close bitcode");

  cl_int status, binary_status;
  const unsigned char *input = bytes;
  cl_program program = clCreateProgramWithBinary(
      test->context, 1, &test->device, &size, &input, &binary_status, &status);
  free(bytes);
  CHECK(status);
  CHECK(binary_status);
  return program;
}

static void build_program(const test_opencl *test, cl_program program,
                          cl_int expected_status) {
  const cl_int status =
      clBuildProgram(program, 1, &test->device, NULL, NULL, NULL);
  if (status == CL_SUCCESS && expected_status == CL_SUCCESS)
    return;

  size_t size;
  CHECK(clGetProgramBuildInfo(program, test->device, CL_PROGRAM_BUILD_LOG, 0,
                              NULL, &size));
  char *log = malloc(size);
  require(log != NULL, "Could not allocate log");
  CHECK(clGetProgramBuildInfo(program, test->device, CL_PROGRAM_BUILD_LOG, size,
                              log, NULL));
  fprintf(stderr, "Build returned %d, expected %d\n%s", status, expected_status,
          log);
  require(status == expected_status, "Unexpected clBuildProgram status");
  require(strstr(log, "Incompatible legacy SPIR builtin declaration") &&
              strstr(log, "_Z10atomic_addPVU3AS1ii") &&
              strstr(log, "_Z10atomic_addPU3AS1Vii"),
          "Missing ABI conflict diagnostic");
  free(log);
}

static void enqueue_one(const test_opencl *test, cl_kernel kernel) {
  const size_t one = 1;
  CHECK(clEnqueueNDRangeKernel(test->queue, kernel, 1, NULL, &one, &one, 0,
                               NULL, NULL));
}

static void test_existing_target(const test_opencl *test, cl_program program) {
  cl_int status;
  cl_kernel kernel = clCreateKernel(program, "atomics", &status);
  CHECK(status);
  cl_int initial = 17;
  cl_mem dest =
      clCreateBuffer(test->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                     sizeof(initial), &initial, &status);
  CHECK(status);
  cl_int output[3] = {-1, -1, -1};
  cl_mem result = clCreateBuffer(test->context, CL_MEM_WRITE_ONLY,
                                 sizeof(output), NULL, &status);
  CHECK(status);
  CHECK(clSetKernelArg(kernel, 0, sizeof(dest), &dest));
  CHECK(clSetKernelArg(kernel, 1, sizeof(result), &result));
  enqueue_one(test, kernel);
  CHECK(clEnqueueReadBuffer(test->queue, result, CL_TRUE, 0, sizeof(output),
                            output, 0, NULL, NULL));
  printf("Atomic readback = %d, %d, %d\n", output[0], output[1], output[2]);
  require(output[0] == 17 && output[1] == 24 && output[2] == 35,
          "Legacy/target builtin readback mismatch");
  CHECK(clReleaseMemObject(result));
  CHECK(clReleaseMemObject(dest));
  CHECK(clReleaseKernel(kernel));
}

static void test_images(const test_opencl *test, cl_program program) {
  const cl_image_format format = {CL_RGBA, CL_SIGNED_INT32};
  cl_image_desc desc = {
      .image_type = CL_MEM_OBJECT_IMAGE2D, .image_width = 1, .image_height = 1};
  cl_int expected[4] = {2, 4, 8, 16};
  cl_int actual[4] = {-1, -1, -1, -1};
  cl_int status;

  cl_mem source =
      clCreateImage(test->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    &format, &desc, expected, &status);
  CHECK(status);
  desc.image_type = CL_MEM_OBJECT_IMAGE2D_ARRAY;
  desc.image_array_size = 1;
  cl_mem dest =
      clCreateImage(test->context, CL_MEM_WRITE_ONLY | CL_MEM_COPY_HOST_PTR,
                    &format, &desc, actual, &status);
  CHECK(status);
  cl_sampler sampler = clCreateSampler(test->context, CL_FALSE, CL_ADDRESS_NONE,
                                       CL_FILTER_NEAREST, &status);
  CHECK(status);
  cl_kernel kernel = clCreateKernel(program, "images", &status);
  CHECK(status);
  CHECK(clSetKernelArg(kernel, 0, sizeof(source), &source));
  CHECK(clSetKernelArg(kernel, 1, sizeof(dest), &dest));
  CHECK(clSetKernelArg(kernel, 2, sizeof(sampler), &sampler));
  enqueue_one(test, kernel);
  const size_t origin[] = {0, 0, 0};
  const size_t region[] = {1, 1, 1};
  CHECK(clEnqueueReadImage(test->queue, dest, CL_TRUE, origin, region, 0, 0,
                           actual, 0, NULL, NULL));
  printf("Image readback = %d, %d, %d, %d\n", actual[0], actual[1], actual[2],
         actual[3]);
  require(memcmp(expected, actual, sizeof(expected)) == 0,
          "Image/sampler ABI readback mismatch");
  CHECK(clReleaseKernel(kernel));
  CHECK(clReleaseSampler(sampler));
  CHECK(clReleaseMemObject(dest));
  CHECK(clReleaseMemObject(source));
}

int main(int argc, char **argv) {
  require(argc == 3, "Expected compatible and conflicting bitcode paths");
  test_opencl test;
  cl_platform_id platform;
  cl_int status;
  CHECK(clGetPlatformIDs(1, &platform, NULL));
  CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &test.device, NULL));
  test.context = clCreateContext(NULL, 1, &test.device, NULL, NULL, &status);
  CHECK(status);
  test.queue = clCreateCommandQueue(test.context, test.device, 0, &status);
  CHECK(status);

  cl_program good = load_program(&test, argv[1]);
  build_program(&test, good, CL_SUCCESS);
  test_existing_target(&test, good);
  test_images(&test, good);
  CHECK(clReleaseProgram(good));

  cl_program bad = load_program(&test, argv[2]);
  build_program(&test, bad, CL_BUILD_PROGRAM_FAILURE);
  CHECK(clReleaseProgram(bad));
  CHECK(clReleaseCommandQueue(test.queue));
  CHECK(clReleaseContext(test.context));
  puts("PASS legacy SPIR builtin ABI execution and build error");
  return EXIT_SUCCESS;
}
