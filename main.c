#include "model.h"

void draw_mnist_digit (f32 *data) {
    for (u32 y = 0; y < 28; ++y) {
        for (u32 x = 0; x < 28; ++x) {
            f32 num = data[x + y * 28];
            u32 col = 232 + (u32)(num * 23);
            printf("\x1b[48;5;%dm  ", col);
        }
        printf("\n");
    }
    printf("\x1b[0m");
}

void create_mnist_model (memory_arena *arena, model_context *model) {
    model_var *input = model_var_create(arena, model, 784, 1, MV_FLAG_INPUT);

    model_var *W0 = model_var_create(arena, model, 16, 784, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);
    model_var *W1 = model_var_create(arena, model, 16, 16, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);
    model_var *W2 = model_var_create(arena, model, 10, 16, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);

    f32 bound0 = sqrtf(6.0f / (784 + 16));
    f32 bound1 = sqrtf(6.0f / (16 + 16));
    f32 bound2 = sqrtf(6.0f / (16 + 10));

    matrix_fill_rand(W0->val, -bound0, bound0);
    matrix_fill_rand(W1->val, -bound1, bound1);
    matrix_fill_rand(W2->val, -bound2, bound2);

    model_var *b0 = model_var_create(arena, model, 16, 1, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);
    model_var *b1 = model_var_create(arena, model, 16, 1, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);
    model_var *b2 = model_var_create(arena, model, 10, 1, MV_FLAG_REQUIRES_GRAD | MV_FLAG_PARAMETER);

    model_var *z0_a = model_var_matrix_mul(arena, model, W0, input, 0);
    model_var *z0_b = model_var_add(arena, model, z0_a, b0, 0);
    model_var *a0 = model_var_relu(arena, model, z0_b, 0);

    model_var *z1_a = model_var_matrix_mul(arena, model, W1, a0, 0);
    model_var *z1_b = model_var_add(arena, model, z1_a, b1, 0);
    model_var *z1_c = model_var_relu(arena, model, z1_b, 0);
    model_var *a1 = model_var_add(arena, model, a0, z1_c, 0);

    model_var *z2_a = model_var_matrix_mul(arena, model, W2, a1, 0);
    model_var *z2_b = model_var_add(arena, model, z2_a, b2, 0);
    model_var *output = model_var_softmax(arena, model, z2_b, MV_FLAG_OUTPUT);

    model_var *y = model_var_create(arena, model, 10, 1, MV_FLAG_DESIRED_OUTPUT);

    model_var *cost = model_var_cross_entropy(arena, model, y, output, MV_FLAG_COST);
}

void print_model_prediction (const char* label_text, f32* output_data, f32* true_labels) {
    printf("\n=== %s ===\n", label_text);
    printf(" Class (Digit) | Confidence (Probability)\n");
    printf("---------------|-------------------------\n");

    u32 predicted_class = 0;
    f32 max_confidence = -1.0f;
    u32 true_class = 0;
    f32 max_true = -1.0f;

    for (u32 i = 0; i < 10; ++i) {
        if (output_data[i] > max_confidence) {
            max_confidence = output_data[i];
            predicted_class = i;
        }
        if (true_labels[i] > max_true) {
            max_true = true_labels[i];
            true_class = i;
        }
    }

    for (u32 i = 0; i < 10; ++i) {
        if (i == predicted_class)
            printf("      [%u]      | %.4f   <-- Predicted\n", i, output_data[i]);
        else 
            printf("       %u       | %.4f\n", i, output_data[i]);
    }

    printf("---------------|-------------------------\n");
    printf(" Result: %s (Network: %u, Ground Truth: %u)\n", 
           (predicted_class == true_class) ? "SUCCESS" : "FAIL", 
           predicted_class, true_class);
    printf("=========================================\n\n");
}

int main (void) {
    memory_arena *perm_arena = arena_create(GiB(1), MiB(1));

    matrix *train_images = matrix_load(perm_arena, 60000, 784, ".venv/train_images.mat");
    matrix *test_images = matrix_load(perm_arena, 10000, 784, ".venv/test_images.mat");
    matrix *train_labels = matrix_create(perm_arena, 60000, 10);
    matrix *test_labels = matrix_create(perm_arena, 10000, 10);

    {
        matrix *train_labels_file = matrix_load(perm_arena, 60000, 1, ".venv/train_labels.mat");
        matrix *test_labels_file = matrix_load(perm_arena, 10000, 1, ".venv/test_labels.mat");

        for (u32 i = 0; i < 60000; ++i) {
            u32 num = train_labels_file->data[i];
            train_labels->data[i * 10 + num] = 1.0f;
        }

        for (u32 i = 0; i < 10000; ++i) {
            u32 num = test_labels_file->data[i];
            test_labels->data[i * 10 + num] = 1.0f;
        }
    }

    draw_mnist_digit(test_images->data);

    for (u32 i = 0; i < 10; ++i)
        printf("%.0f ", test_labels->data[i]);

    printf("\n\n");

    model_context *model = model_create(perm_arena);
    create_mnist_model(perm_arena, model);
    model_compile(perm_arena, model);

    memcpy(model->input->val->data, test_images->data, sizeof(f32) * 784);
    model_feedforward(model);

    print_model_prediction("PRE-TRAINING OUTPUT", model->output->val->data, test_labels->data);

    model_training_desc training_desc = {
        .train_images = train_images,
        .train_labels = train_labels,
        .test_images = test_images,
        .test_labels = test_labels,
        .epochs = 10,
        .batch_size = 50,
        .learning_rate = 0.01f
    };

    model_train(model, &training_desc);
    
    memcpy(model->input->val->data, test_images->data, sizeof(f32) * 784);
    model_feedforward(model);

    print_model_prediction("POST-TRAINING OUTPUT", model->output->val->data, test_labels->data);

    return 0;
}
