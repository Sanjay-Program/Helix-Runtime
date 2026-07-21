#include "bdna.h"
#include <stdio.h>

int main() {
    bdna_init();
    printf("BDNA Pipeline Example (Face Mesh + Pose)\n\n");

    /* Create dummy image */
    int64_t shape[3] = {480, 640, 3};
    bdna_tensor_t* img = bdna_tensor_create(shape, 3, BDNA_F32);
    bdna_tensor_fill_f32(img, 128.0f);

    /* Face mesh pipeline */
    bdna_pipeline_t* face = bdna_pipeline_create("face_mesh");
    bdna_face_mesh_result_t face_result;
    bdna_pipeline_face_mesh(face, img, &face_result);
    printf("Face Mesh: %d landmarks, score=%.3f\n", face_result.num_landmarks, face_result.score);
    printf("  Face rect: [%.2f, %.2f, %.2f, %.2f]\n",
           face_result.face_rect[0], face_result.face_rect[1],
           face_result.face_rect[2], face_result.face_rect[3]);

    /* Pose pipeline */
    bdna_pipeline_t* pose = bdna_pipeline_create("pose");
    bdna_pose_result_t pose_result;
    bdna_pipeline_pose(pose, img, &pose_result);
    printf("Pose: %d landmarks, score=%.3f\n", pose_result.num_landmarks, pose_result.score);

    bdna_pipeline_destroy(face);
    bdna_pipeline_destroy(pose);
    bdna_tensor_free(img);
    bdna_deinit();
    return 0;
}
