seed = 0
deterministic = False
checkpoint_config = dict(interval=1, max_keep_ckpts=50, save_last=True)
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
load_from = None
resume_from = '/mnt/e/PlanC/bevfusion-main/runs/run-9a136b30/epoch_2.pth'
cudnn_benchmark = True
fp16 = dict(loss_scale=dict(growth_interval=2000))
max_epochs = 200
runner = dict(type='EpochBasedRunner', max_epochs=200)
work_dir = './work_dirs/kitti_radar/transfusion_sec_camlidar'
dataset_type = 'KittiRadarDataset'
dataset_root = './data/kitti_radar'
info_prefix = 'kitti_radar'
classes = ['Car', 'Truck', 'Cyclist']
img_size = [480, 640]
point_cloud_range = [-30.0, -30.0, -3.0, 30.0, 30.0, 3.0]
voxel_size = [0.3, 0.3, 0.2]
train = True
early_stop_patience = 8
save_best = True
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(
        type='KittiRadarDataset',
        dataset_root='./data/kitti_radar',
        ann_file='./data/kitti_radar/kitti_radar_infos_train.pkl',
        modality=dict(use_camera=True, use_lidar=True, use_radar=False),
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=8,
                use_dim=[0, 1, 2, 3, 4, 5, 6, 7]),
            dict(
                type='LoadAnnotations3D',
                with_bbox_3d=True,
                with_label_3d=True),
            dict(
                type='ObjectPaste',
                db_sampler=dict(
                    dataset_root='./data/kitti_radar',
                    info_path=
                    './data/kitti_radar/kitti_radar_dbinfos_train.pkl',
                    rate=1.0,
                    prepare=dict(
                        filter_by_difficulty=[-1],
                        filter_by_min_points=dict(Car=3, Truck=3, Cyclist=1)),
                    classes=['Car', 'Truck', 'Cyclist'],
                    sample_groups=dict(Car=6, Truck=10, Cyclist=8),
                    points_loader=dict(
                        type='LoadPointsFromFile',
                        coord_type='LIDAR',
                        load_dim=8,
                        use_dim=[0, 1, 2, 3, 4, 5, 6, 7]))),
            dict(
                type='ImageAug3D',
                final_dim=[480, 640],
                resize_lim=[1.0, 1.0],
                bot_pct_lim=[0.0, 0.0],
                rot_lim=[0.0, 0.0],
                rand_flip=True,
                is_train=True),
            dict(
                type='GlobalRotScaleTrans',
                resize_lim=[1.0, 1.0],
                rot_lim=[-0.785398, 0.785398],
                trans_lim=0.5,
                is_train=True),
            dict(
                type='PointsRangeFilter',
                point_cloud_range=[-30.0, -30.0, -3.0, 30.0, 30.0, 3.0]),
            dict(
                type='ObjectRangeFilter',
                point_cloud_range=[-30.0, -30.0, -3.0, 30.0, 30.0, 3.0]),
            dict(type='ObjectNameFilter', classes=['Car', 'Truck', 'Cyclist']),
            dict(
                type='ImageNormalize',
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
            dict(
                type='DefaultFormatBundle3D',
                classes=['Car', 'Truck', 'Cyclist']),
            dict(
                type='Collect3D',
                keys=['points', 'img', 'gt_bboxes_3d', 'gt_labels_3d'],
                meta_keys=[
                    'camera_intrinsics', 'camera2ego', 'lidar2ego',
                    'lidar2camera', 'lidar2image', 'camera2lidar',
                    'img_aug_matrix', 'lidar_aug_matrix'
                ])
        ]),
    val=dict(
        type='KittiRadarDataset',
        dataset_root='./data/kitti_radar',
        ann_file='./data/kitti_radar/kitti_radar_infos_val.pkl',
        modality=dict(use_camera=True, use_lidar=True, use_radar=False),
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=8,
                use_dim=[0, 1, 2, 3, 4, 5, 6, 7]),
            dict(
                type='LoadAnnotations3D',
                with_bbox_3d=True,
                with_label_3d=True),
            dict(
                type='ImageAug3D',
                final_dim=[480, 640],
                resize_lim=[1.0, 1.0],
                bot_pct_lim=[0.0, 0.0],
                rot_lim=[0.0, 0.0],
                rand_flip=False,
                is_train=False),
            dict(
                type='GlobalRotScaleTrans',
                resize_lim=[1.0, 1.0],
                rot_lim=[0.0, 0.0],
                trans_lim=0.0,
                is_train=False),
            dict(
                type='PointsRangeFilter',
                point_cloud_range=[-30.0, -30.0, -3.0, 30.0, 30.0, 3.0]),
            dict(
                type='ImageNormalize',
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
            dict(
                type='DefaultFormatBundle3D',
                classes=['Car', 'Truck', 'Cyclist']),
            dict(
                type='Collect3D',
                keys=['points', 'img'],
                meta_keys=[
                    'camera_intrinsics', 'camera2ego', 'lidar2ego',
                    'lidar2camera', 'lidar2image', 'camera2lidar',
                    'img_aug_matrix', 'lidar_aug_matrix'
                ])
        ]),
    test=dict(
        type='KittiRadarDataset',
        dataset_root='./data/kitti_radar',
        ann_file='./data/kitti_radar/kitti_radar_infos_test.pkl',
        modality=dict(use_camera=True, use_lidar=True, use_radar=False),
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=8,
                use_dim=[0, 1, 2, 3, 4, 5, 6, 7]),
            dict(
                type='ImageAug3D',
                final_dim=[480, 640],
                resize_lim=[1.0, 1.0],
                bot_pct_lim=[0.0, 0.0],
                rot_lim=[0.0, 0.0],
                rand_flip=False,
                is_train=False),
            dict(
                type='GlobalRotScaleTrans',
                resize_lim=[1.0, 1.0],
                rot_lim=[0.0, 0.0],
                trans_lim=0.0,
                is_train=False),
            dict(
                type='ImageNormalize',
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
            dict(
                type='DefaultFormatBundle3D',
                classes=['Car', 'Truck', 'Cyclist']),
            dict(
                type='Collect3D',
                keys=['points', 'img'],
                meta_keys=[
                    'camera_intrinsics', 'camera2ego', 'lidar2ego',
                    'lidar2camera', 'lidar2image', 'camera2lidar',
                    'img_aug_matrix', 'lidar_aug_matrix'
                ])
        ]))
optimizer = dict(
    type='AdamW',
    lr=0.0002,
    betas=[0.9, 0.999],
    eps=1e-08,
    weight_decay=0.01,
    paramwise_cfg=dict(norm_decay_mult=0.0, bias_decay_mult=0.0))
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(
    policy='CosineAnnealing',
    by_epoch=True,
    warmup='linear',
    warmup_iters=1500,
    warmup_ratio=0.001,
    warmup_by_epoch=False,
    min_lr_ratio=0.001)
evaluation = dict(
    interval=1, metric='custom_kitti_radar', save_best='mAP_3D@0.5')
model = dict(
    type='BEVFusion',
    encoders=dict(
        camera=dict(
            backbone=dict(type='ResNet', depth=50, out_indices=[1, 2, 3]),
            neck=dict(
                type='GeneralizedLSSFPN',
                in_channels=[512, 1024, 2048],
                out_channels=256,
                start_level=0,
                num_outs=3,
                norm_cfg=dict(type='BN2d', requires_grad=True),
                act_cfg=dict(type='ReLU', inplace=True),
                upsample_cfg=dict(mode='bilinear', align_corners=False)),
            vtransform=dict(
                type='DepthLSSTransform',
                in_channels=256,
                out_channels=80,
                image_size=[480, 640],
                feature_size=[60, 80],
                xbound=[-30.0, 30.0, 2.4],
                ybound=[-30.0, 30.0, 2.4],
                zbound=[-5.0, 5.0, 10.0],
                dbound=[1.0, 30.0, 0.5],
                add_depth_features=False,
                depth_input='scalar',
                downsample=1)),
        lidar=dict(
            voxelize=dict(
                max_num_points=20,
                point_cloud_range=[-30.0, -30.0, -3.0, 30.0, 30.0, 3.0],
                voxel_size=[0.3, 0.3, 0.2],
                max_voxels=[80000, 100000]),
            backbone=dict(
                type='SparseEncoder',
                in_channels=8,
                sparse_shape=[200, 200, 31],
                output_channels=128,
                order=['conv', 'norm', 'act'],
                encoder_channels=[[16, 16, 32], [32, 32, 64], [64, 64, 128],
                                  [128, 128]],
                encoder_paddings=[[0, 0, 1], [0, 0, 1], [0, 0, [1, 1, 0]],
                                  [0, 0]],
                block_type='basicblock'))),
    fuser=dict(type='ConvFuser', in_channels=[80, 128], out_channels=256),
    heads=dict(
        object=dict(
            type='CenterHead',
            in_channels=512,
            class_weights=[1.0, 1.5, 1.3],
            dim_priors=dict(
                Car=[2.11, 4.75, 1.93],
                Truck=[3.16, 9.7, 3.15],
                Cyclist=[0.73, 1.72, 1.53]),
            train_cfg=dict(
                grid_size=[200, 200, 1],
                voxel_size=[0.3, 0.3, 0.2],
                out_size_factor=8,
                code_weights=[
                    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0
                ],
                max_objs=500,
                dense_reg=1,
                gaussian_overlap=0.3,
                min_radius=2,
                point_cloud_range=[-30.0, -30.0, -3.0, 30.0, 30.0, 3.0]),
            test_cfg=dict(
                grid_size=[200, 200, 1],
                nms_type='rotate',
                nms_thr=0.3,
                pre_max_size=2000,
                post_max_size=500,
                score_threshold=0.1,
                min_radius=[4.0, 6.0, 2.0],
                post_center_limit_range=[-25, -25, -10, 25, 25, 10]),
            tasks=[['Car'], ['Truck'], ['Cyclist']],
            common_heads=dict(
                reg=[2, 2], height=[1, 2], dim=[3, 2], rot=[2, 2], vel=[2, 2]),
            bbox_coder=dict(
                type='CenterPointBBoxCoder',
                pc_range=[-30.0, -30.0, -3.0, 30.0, 30.0, 3.0],
                post_center_range=[-25, -25, -10, 25, 25, 10],
                max_num=500,
                score_threshold=0.1,
                out_size_factor=8,
                voxel_size=[0.3, 0.3, 0.2],
                code_size=9))),
    decoder=dict(
        backbone=dict(
            type='SECOND',
            in_channels=256,
            out_channels=[128, 256],
            layer_nums=[5, 5],
            layer_strides=[1, 1],
            norm_cfg=dict(type='BN', eps=0.001, momentum=0.01),
            conv_cfg=dict(type='Conv2d', bias=False)),
        neck=dict(
            type='SECONDFPN',
            in_channels=[128, 256],
            out_channels=[256, 256],
            upsample_strides=[1, 1],
            norm_cfg=dict(type='BN', eps=0.001, momentum=0.01),
            upsample_cfg=dict(type='deconv', bias=False),
            use_conv_for_no_stride=True)))
custom_hooks = [
    dict(type='EarlyStoppingHook', metric_keys=['mAP_3D@0.5'], patience=8)
]
run_dir = 'runs/run-dfa7624d'
