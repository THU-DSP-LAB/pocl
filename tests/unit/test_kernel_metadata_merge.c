/* SPDX-License-Identifier: MIT */

#include "pocl_binary.h"
#include "pocl_shared.h"
#include "pocl_util.h"

#include "pocl_build_kernel_metadata.inc"

#define REQUIRE(condition)                                                    \
  do                                                                          \
    {                                                                         \
      if (!(condition))                                                       \
        {                                                                     \
          fprintf (stderr, "line %d: %s\n", __LINE__, #condition);            \
          exit (EXIT_FAILURE);                                                \
        }                                                                     \
    }                                                                         \
  while (0)

enum
{
  FIRST = 0,
  SECOND,
  THIRD,
  SLOTS,
  ARGUMENTS = 2
};

typedef struct
{
  struct _cl_program program;
  pocl_program_device_state states[SLOTS];
  char *logs[SLOTS];
  pocl_kernel_metadata_t kernel;
} fixture;

static pocl_kernel_metadata_t
signature (const char *type_name, cl_uint named_arg)
{
  pocl_kernel_metadata_t result
      = { .name = strdup ("mixed"),
          .num_args = ARGUMENTS,
          .has_arg_metadata = POCL_OPTIONAL_ARG_METADATA };
  result.arg_info = calloc (ARGUMENTS, sizeof (*result.arg_info));
  REQUIRE (result.name && result.arg_info);
  pocl_argument_info *known = &result.arg_info[named_arg];
  known->type_name = strdup (type_name);
  known->name = strdup (named_arg == 0 ? "a" : "b");
  REQUIRE (known->type_name && known->name);
  known->type_size = sizeof (cl_int);
  known->address_qualifier = CL_KERNEL_ARG_ADDRESS_PRIVATE;
  known->access_qualifier = CL_KERNEL_ARG_ACCESS_NONE;
  result.arg_info[1 - named_arg].type_qualifier
      = POCL_ARG_TYPE_QUALIFIER_UNAVAILABLE;
  return result;
}

static void
init_fixture (fixture *test, cl_uint slot, pocl_kernel_metadata_t signature)
{
  test->program.num_devices = SLOTS;
  test->program.device_state = test->states;
  test->program.build_log = test->logs;
  test->kernel = signature;
  test->states[slot].status = CL_BUILD_SUCCESS;
  test->states[slot].output_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
  REQUIRE (adopt_kernel_set (&test->program, slot,
                             (kernel_metadata_set){ 1, &test->kernel })
           == CL_SUCCESS);
  refresh_shared_arguments (&test->program);
}

static cl_int
merge_slot (fixture *test, cl_uint slot, pocl_kernel_metadata_t signature)
{
  test->states[slot].status = CL_BUILD_SUCCESS;
  test->states[slot].output_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
  cl_int status = merge_kernel_set (&test->program, slot,
                                    (kernel_metadata_set){ 1, &signature });
  if (status != CL_SUCCESS)
    test->states[slot].status = CL_BUILD_ERROR;
  pocl_free_kernel_metadata (&test->program, &signature);
  refresh_shared_arguments (&test->program);
  return status;
}

static void
verify_argument (const fixture *test, cl_uint index, const char *type_name)
{
  const pocl_argument_info *arg = &test->kernel.arg_info[index];
  REQUIRE (pocl_argument_metadata (arg, test->kernel.has_arg_metadata)
           == POCL_OPTIONAL_ARG_METADATA);
  REQUIRE (strcmp (arg->type_name, type_name) == 0);
  REQUIRE (strcmp (arg->name, index == 0 ? "a" : "b") == 0);
  REQUIRE (arg->address_qualifier == CL_KERNEL_ARG_ADDRESS_PRIVATE);
  REQUIRE (arg->access_qualifier == CL_KERNEL_ARG_ACCESS_NONE);
  REQUIRE (arg->type_qualifier == CL_KERNEL_ARG_TYPE_NONE);
}

static void
test_slot_order (cl_uint first, cl_uint second)
{
  fixture test = { 0 };
  init_fixture (&test, first, signature ("int", first));
  const pocl_argument_info *unknown = &test.kernel.arg_info[second];
  REQUIRE (pocl_argument_metadata (unknown, test.kernel.has_arg_metadata)
           == 0);

  REQUIRE (merge_slot (&test, second, signature ("float", second))
           == CL_SUCCESS);
  verify_argument (&test, FIRST, first == FIRST ? "int" : "float");
  verify_argument (&test, SECOND, first == SECOND ? "int" : "float");
  REQUIRE (test.kernel.total_argument_storage_size
           == ARGUMENTS * sizeof (cl_int));
  REQUIRE (test.kernel.device_layouts[first].arg_info[second].type_name
           == NULL);

  /* The third slot conflicts with the second, whose type was absent in the
     original signature. A failed candidate must leave both arguments intact.
   */
  REQUIRE (merge_slot (&test, THIRD, signature ("uint", second))
           == CL_BUILD_PROGRAM_FAILURE);
  REQUIRE (strstr (test.logs[THIRD], "Kernel signature mismatch") != NULL);
  verify_argument (&test, second, "float");

  /* After resetting the only slot that knew the type, a replacement can
     supply another type without comparing against stale shared metadata. */
  test.states[second].status = CL_BUILD_IN_PROGRESS;
  pocl_kernel_device_layout *layout = &test.kernel.device_layouts[second];
  pocl_kernel_metadata_t removed
      = { .num_args = ARGUMENTS, .arg_info = layout->arg_info };
  layout->arg_info = NULL;
  pocl_free_kernel_metadata (&test.program, &removed);
  REQUIRE (merge_slot (&test, second, signature ("uint", second))
           == CL_SUCCESS);
  verify_argument (&test, second, "uint");
  free (test.logs[THIRD]);
  pocl_free_kernel_metadata (&test.program, &test.kernel);
}

int
main (void)
{
  test_slot_order (FIRST, SECOND);
  test_slot_order (SECOND, FIRST);
  puts ("Complementary metadata merged in both slot orders and conflicts "
        "rejected");
  return EXIT_SUCCESS;
}
